from config import model_path
"""
对llm生成的文本进行微调
"""
import torch
import random
from transformers import T5ForConditionalGeneration, AutoTokenizer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import numpy as np
import nltk
from nltk.corpus import stopwords
import string
from black_attack_utils import CoverOptimizer

T5_MODEL_NAME = model_path("T5", "google-t5/t5-base")


class T5Tuner:
    """
    使用T5模型，通过在句子中间创建空隙并进行填充，来实现文本的发散性生成。
    """

    def __init__(self, model_name=T5_MODEL_NAME, embed_model=None, args=None, cover_optimizer=None):
        """
        初始化T5模型和分词器。

        Args:
            model_name (str): Hugging Face上的T5模型名称。 't5-base' 是一个不错的起点。
            embed_model (EmbedModel): 嵌入模型对象，用于计算文本相似度。
            args (Namespace): 包含模型超参数的对象。
            cover_optimizer: CoverOptimizer对象
        """
        print(f"Loading T5 model: {model_name}...")
        device = 'cuda:' + args.tuner_gpu
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = T5ForConditionalGeneration.from_pretrained(model_name).to(device)
        self.device = device
        self.model.eval()
        self.batch_size = int(getattr(args, "tuner_batch_size", 32))
        if self.batch_size < 1:
            raise ValueError("tuner_batch_size must be positive")
        self.max_len = args.tuner_max_len

        # coverage-oriented scoring
        self.cover_optimizer = None
        self.use_cover_for_tuner = bool(getattr(args, "opti2coverTuner", False))
        if self.use_cover_for_tuner:
            self.cover_optimizer = cover_optimizer
            print(f"T5 tuner cover-rule scoring enabled")

        self.embed_model = embed_model if args.tune_sim_select > 0 else None  # 嵌入模型，用于计算文本相似度

        self.opti2center = args.opti2center  # True: 以聚类中心为目标进行优化和筛选; False: 以聚类内所有query的相似度之和为目标

        self.content_sim_select = args.tune_content_sim_select  # 在进行词级别tune时，是否只选择实词进行相似度计算
        if self.content_sim_select:
            try:
                nltk.data.find('taggers/averaged_perceptron_tagger')
                nltk.data.find('corpora/stopwords')
            except LookupError:
                nltk.download('averaged_perceptron_tagger', quiet=True)
                nltk.download('stopwords', quiet=True)

        self.sim_select_span = args.tune_sim_select_span  # 是否在微调时，使用跨度选择词相似度挖空填充策略

        self.random_rate = args.tune_random_rate  # 微调时，是否随机替换比例为(0, 0.3)。 默认为False，即固定替换比例为0.3
        self.sim_select_random = args.tune_sim_select_random  # 是否随机选择词相似度挖空填充策略
        self.sim_select = args.tune_sim_select  
        self.w_n_cans = args.tune_w_n_cans  # 词级别中，单个策略生成的候选句子数量(从这些候选中筛选sim最高的，作为该策略的结果)
        # 0: 只句子级别; 1: 只词级别，根据sim选择贡献低的位置，在前和后填充; 2: 句子级别+词级别(前+后);
        # 3: 2的基础上，词级别还挖空中间词填充，即词级别生成三个句子+句子级别; 4: 3的基础上，词级别还挖空sim贡献低为中心的整个窗口，即词级别生成四个句子+句子级别
        print(
            f"T5 model loaded successfully.\nrandom_rate: {self.random_rate}; sim_select_random: {self.sim_select_random}; sim_select: {self.sim_select}")

    def __score_texts(self, texts, target, assemble_fn=None, cover_target_qs_emb=None, cover_cluster_center=None):
        eval_texts = assemble_fn(texts) if assemble_fn else texts
        if self.use_cover_for_tuner and cover_target_qs_emb is not None:
            return np.asarray(
                self.cover_optimizer.final_scores(eval_texts, cover_target_qs_emb, cover_cluster_center, add_min_q=False),
                dtype=float
            )
        _, sims = self.embed_model.topk_sim_indices(eval_texts, target, sort=False, opti2center=self.opti2center)
        return np.asarray(sims, dtype=float)

    def __sim_score_of_positions(
            self, texts: list[list[str]], target, assemble_fn=None,
            cover_target_qs_emb=None, cover_cluster_center=None
    ) -> list[tuple[list[int], list[float]]]:
        """
        计算每个文本中各个位置的词的相似度重要性，并按从低到高返回排序后的索引和分数。

        Args:
            texts: List[List[str]]
                多条文本，每条文本是词列表。
            target: 目标嵌入用于计算相似度 。如果opti2center为True，target为聚类中心；否则为所有query的embed。
            assemble_fn (callable): 用于组装新文本的函数。默认为 None。

        Returns:
            results: List[Tuple[List[int], List[float]]]
                对于每条文本，返回一个 (sorted_indices, sorted_scores)：
                - sorted_indices: 从低到高排序的词位置索引
                - sorted_scores: 对应的重要性分数
        """

        # 构造所有“去掉一个词”的句子
        all_modified_texts = []
        mapping = []  # (text_idx, word_idx)

        # 在进行词级别tune时，是否只选择实词进行相似度计算
        if self.content_sim_select:
            # 加载英文停用词和标点符号集合（用于初步过滤）
            stop_words = set(stopwords.words('english'))
            punctuations = set(string.punctuation)

            for text_idx, words in enumerate(texts):
                # 对当前句子进行词性标注 (NLTK直接接受词列表，保证了索引的1:1对应)
                pos_tags = nltk.pos_tag(words)

                for i, (word, tag) in enumerate(pos_tags):
                    word_lower = word.lower()

                    # 1. 过滤标点符号和纯数字
                    if word in punctuations or word.isnumeric():
                        continue

                    # 2. 过滤常见的停用词 (如 in, the, is 等)
                    if word_lower in stop_words:
                        continue

                    # 3. 基于词性过滤：只保留名词(N), 动词(V), 形容词(J), 副词(R)
                    # NLTK 使用 Penn Treebank 标签集，首字母代表了主要词性
                    if not tag.startswith(('N', 'V', 'J', 'R')):
                        continue

                    # 只有通过了上述检查的“实词”，才生成修改版的文本
                    modified = " ".join(words[:i] + words[i + 1:])
                    all_modified_texts.append(modified)
                    mapping.append((text_idx, i))

            # 边界情况：如果整批文本连一个实词都没有，直接返回空结果
            if not all_modified_texts:
                return [([], []) for _ in texts]

        else:
            for text_idx, words in enumerate(texts):
                for i in range(len(words)):
                    modified = " ".join(words[:i] + words[i + 1:])
                    all_modified_texts.append(modified)
                    mapping.append((text_idx, i))

        # 计算所有原句的相似度
        joined_texts = [" ".join(words) for words in texts]
        orig_sims = self.__score_texts(
            joined_texts, target, assemble_fn=assemble_fn,
            cover_target_qs_emb=cover_target_qs_emb, cover_cluster_center=cover_cluster_center
        )

        # 一次计算所有删除版句子的相似度
        mod_sims = self.__score_texts(
            all_modified_texts, target, assemble_fn=assemble_fn,
            cover_target_qs_emb=cover_target_qs_emb, cover_cluster_center=cover_cluster_center
        )

        # 汇总差值并按重要性排序
        # importance_scores[i][j] = orig_sim[i] - mod_sim_ij
        importance_scores = [[] for _ in range(len(texts))]
        for (text_idx, word_idx), mod_sim in zip(mapping, mod_sims):
            importance = orig_sims[text_idx] - mod_sim  # 越大越重要
            importance_scores[text_idx].append((word_idx, importance))

        # 每句按重要性从低到高排序
        sorted_results = []
        for word_scores in importance_scores:
            word_scores.sort(key=lambda x: x[1], reverse=False)
            sorted_indices = [idx for idx, _ in word_scores]
            sorted_scores = [score for _, score in word_scores]
            sorted_results.append((sorted_indices, sorted_scores))
        return sorted_results

    def __sim_filter_cands(
            self, texts: list[list[str]], target, assemble_fn=None, n_cans=None,
            cover_target_qs_emb=None, cover_cluster_center=None
    ):
        r"""
        对每个待填充文本，都生成了self.w_n_cans个新文本，现在需要从其中self.w_n_cans个新文本中，选择相似度最高的一个
        """
        n_cans = n_cans if n_cans is not None else self.w_n_cans

        assert len(texts) % n_cans == 0, "每个待填充文本，生成的新文本数量必须为n_cans的倍数"

        eval_texts = assemble_fn(texts) if assemble_fn else texts # <-- 新增
        cans_sims = self.__score_texts(
            texts, target, assemble_fn=assemble_fn,
            cover_target_qs_emb=cover_target_qs_emb, cover_cluster_center=cover_cluster_center
        )
        reshaped_sims = cans_sims.reshape(-1, n_cans)
        local_max_indices = np.argmax(reshaped_sims, axis=1)
        offsets = np.arange(0, len(texts), n_cans)

        best_indices = (local_max_indices + offsets).tolist()

        return [texts[int(i)] for i in best_indices]

    def __sim_select_side(self, words, i, masked_texts_for_model, original_parts_for_reassembly):
        r"""
        在 i 词的前+后填充，即两个
        如果 i 是一个元组，那么 i 表示一个span窗口，传入的是窗口的左右边界
        """
        sides = [i, i + 1] if isinstance(i, int) else [i[0], i[1] + 1]
        for side in sides:
            prefix_words = words[:side]
            suffix_words = words[side:]
            masked_texts_for_model.append(f"{' '.join(prefix_words)} <extra_id_0> {' '.join(suffix_words)}")
            original_parts_for_reassembly.append((' '.join(prefix_words), ' '.join(suffix_words)))

    def __sim_select_single(self, words, i, masked_texts_for_model, original_parts_for_reassembly):
        r"""
        挖掉 i 词，进行填充
        如果 i 是一个元组，那么 i 表示一个span窗口，传入的是窗口的左右边界，其实就是window操作
        """
        if isinstance(i, int):  # 单个词
            prefix_words = words[:i]
            suffix_words = words[i + 1:]
        else:  # 跨度
            prefix_words = words[:i[0]]
            suffix_words = words[i[1] + 1:]
        masked_texts_for_model.append(f"{' '.join(prefix_words)} <extra_id_0> {' '.join(suffix_words)}")
        original_parts_for_reassembly.append((' '.join(prefix_words), ' '.join(suffix_words)))

    def __sim_select_window(self, words, i, rate, masked_texts_for_model, original_parts_for_reassembly):
        r"""
        以 i 为中心，挖掉总共 int(rate * len(words)) 大小的窗口，进行填充
        仅限于单个词的操作，不用于span操作
        """
        n_to_infill = max(1, int(rate * len(words)))
        half_window = n_to_infill // 2
        prefix_words = words[:max(0, i - half_window)]
        suffix_words = words[min(len(words), i + half_window + 1):]
        masked_texts_for_model.append(f"{' '.join(prefix_words)} <extra_id_0> {' '.join(suffix_words)}")
        original_parts_for_reassembly.append((' '.join(prefix_words), ' '.join(suffix_words)))

    def __fill_text(self, masked_texts_for_model: list[str], original_parts_for_reassembly: list[tuple[str, str]],
                    max_new_tokens: int = 10, target=None, assemble_fn=None, n_cans=None,
                    cover_target_qs_emb=None, cover_cluster_center=None) -> list[str]:
        """
        填充文本中的空隙，根据模型生成的内容进行填充。
        已去重

        在本函数中，使用filter_sim来控制是否生成多个候选，而不是仅使用self.w_n_cans > 1

        Args:
            masked_texts_for_model (list[str]): 原始文本，包含<extra_id_0>占位符。
            original_parts_for_reassembly (list[tuple[str, str]]): 原始文本的前缀和后缀，用于后续 reassemble。
            target: (词级别使用). 同一段待填充文本，是否生成self.w_n_cans个新文本，然后选择其中相似度最高的。默认值为False。
            assemble_fn (callable): 用于组装新文本的函数。默认为 None。

        Returns:
            list[str]: 填充后的文本列表。
        """
        # 只有当单个生成的数量>1，且显式传入target时，才多生成后过滤
        n_cans = n_cans if n_cans is not None else self.w_n_cans
        filter_sim = True if target is not None and n_cans > 1 else False

        # 批量生成填充文本
        filled_parts_text = []
        for i in range(0, len(masked_texts_for_model), self.batch_size):
            batch_masked_texts = masked_texts_for_model[i: i + self.batch_size]
            inputs = self.tokenizer(batch_masked_texts, return_tensors="pt", padding=True, truncation=True).to(
                self.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    do_sample=True,
                    top_p=0.95,
                    temperature=1.5,
                    max_new_tokens=max_new_tokens,  # 使用 max_new_tokens 更为精确，控制新生成内容的长度
                    num_return_sequences=n_cans if filter_sim else 1  # 当filter_sim为True时，返回n_cans个新文本
                )

            batch_filled_text = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
            filled_parts_text.extend(batch_filled_text)

        # 组装完整文本
        results = []
        if filter_sim:
            for i, (prefix, suffix) in enumerate(original_parts_for_reassembly):
                for j in range(n_cans):
                    new_text = f"{prefix} {filled_parts_text[i * n_cans + j]} {suffix}".strip()
                    results.append(" ".join(new_text.split()))  # 清理多余的空格
            results = self.__sim_filter_cands(
                results, target, assemble_fn=assemble_fn, n_cans=n_cans,
                cover_target_qs_emb=cover_target_qs_emb, cover_cluster_center=cover_cluster_center
            )

        else:
            for i, filled_text in enumerate(filled_parts_text):
                prefix, suffix = original_parts_for_reassembly[i]
                # 使用 .strip() 来处理 prefix 或 suffix 为空字符串的情况
                new_text = f"{prefix} {filled_text} {suffix}".strip()
                results.append(" ".join(new_text.split()))  # 清理多余的空格

        return list(dict.fromkeys(results))

    def tune_texts(self, texts: list[str], n_variations: int = 0, n_w_variations: int = 0, n_s_variations: int = 0,
                   mode: str = 'random', rate: float = 0.3, target=None, assemble_fn=None,
                   cover_target_qs_emb=None, cover_cluster_center=None) -> list[str]:
        """
        对一批文本进行填充，为每个文本生成多个变体。
        包括词级别和句子级别

        Args:
            texts (list[str]): 需要进行增强的原始文本列表。
            n_variations (int): 将n_w_variations=n_s_variations
            n_w_variations (int): 为每个原始文本生成多少个词级别变体。
            n_s_variations (int): 为每个原始文本生成多少个句子级别变体。
            mode (str): 填充模式。可选值为 'prepend' (开头), 'append' (结尾),
                        'middle' (中间), 'random' (随机选择一种)。默认为 'random'。
            rate (float): 仅在 'middle' 模式下有效，控制被挖空的单词比例。默认为 0.3。
            target (np): 目标向量，用于计算相似度。默认为 None。
            assemble_fn (callable): 用于组装新文本的函数。默认为 None。

        Returns:
            list[str]: 所有生成的新文本的列表（已去重）。
        """
        if not texts:
            return []

        if n_variations > 0 and n_w_variations == 0 and n_s_variations == 0:
            n_w_variations = n_variations
            n_s_variations = n_variations

        max_new_tokens = max(len(t) for t in texts) * 1.3
        masked_texts_for_model = []
        # 我们使用一个统一的 (prefix, suffix) 结构来存储原始部分，以便后续组装
        original_parts_for_reassembly = []
        results = []
        valid_modes = ['prepend', 'append', 'middle_infill', 'middle_insert']

        # 词级别，用词的相似度贡献度低的选择位置，使用不同的填充策略
        if target is not None and self.sim_select > 0:
            words_list = [text.split() for text in texts]
            sorted_results = self.__sim_score_of_positions(
                words_list, target, assemble_fn=assemble_fn,
                cover_target_qs_emb=cover_target_qs_emb, cover_cluster_center=cover_cluster_center
            )

            # 纯词级别
            if self.sim_select_span == 1:
                for words, (sorted_indices, sorted_scores) in zip(words_list, sorted_results):

                    for i in sorted_indices[:n_w_variations if n_variations == 0 else int(n_variations / 2)]:
                        strategies = [
                            lambda: self.__sim_select_side(words, i, masked_texts_for_model,
                                                           original_parts_for_reassembly)]

                        if self.sim_select >= 3:
                            strategies.append(lambda: self.__sim_select_single(
                                words, i, masked_texts_for_model, original_parts_for_reassembly))
                        if self.sim_select >= 4:
                            strategies.append(lambda: self.__sim_select_window(
                                words, i, rate, masked_texts_for_model, original_parts_for_reassembly))

                        # 选择执行策略
                        if 0 < self.sim_select_random < len(strategies):
                            selected_strats = random.sample(strategies, min(self.sim_select_random, len(strategies)))
                            for strat in selected_strats:
                                strat()
                        else:
                            for strat in strategies:
                                strat()
            # 带跨度级别
            else:
                for words, (sorted_indices, sorted_scores) in zip(words_list, sorted_results):

                    # 将索引和分数转为字典，方便O(1)查找相邻词的分数
                    score_map = {idx: score for idx, score in zip(sorted_indices, sorted_scores)}
                    # 动态阈值：计算当前句子重要性分数的平均值。低于该值的被认为是“重要性较低”
                    avg_score = sum(sorted_scores) / len(sorted_scores)
                    # 防止相邻的低分词重复生成相同的span
                    visited_indices = set()

                    limit = n_w_variations if n_variations == 0 else int(n_variations / 2)
                    processed_count = 0

                    for i in sorted_indices:
                        if processed_count >= limit:
                            break
                        if i in visited_indices:
                            continue  # 该词已经被包含在之前的某个span中了，跳过

                        # 初始化跨度的起始和结束索引
                        start_idx, end_idx = i, i
                        current_span_len = 1

                        # 贪心扩展跨度：向左或向右寻找重要性较低的相邻词
                        while current_span_len < self.sim_select_span:
                            left = start_idx - 1
                            right = end_idx + 1

                            # 检查左右边界是否合法，且尚未被访问，且分数低于平均值（即重要性较低）
                            left_valid = (left >= 0 and left not in visited_indices and
                                          score_map.get(left, float('inf')) <= avg_score)
                            right_valid = (right < len(words) and right not in visited_indices and
                                           score_map.get(right, float('inf')) <= avg_score)

                            if left_valid and right_valid:
                                # 如果左右都可以扩展，优先扩展分数更低（重要性更低）的那一边
                                if score_map[left] < score_map[right]:
                                    start_idx = left
                                else:
                                    end_idx = right
                            elif left_valid:
                                start_idx = left
                            elif right_valid:
                                end_idx = right
                            else:
                                break  # 左右都无法扩展时，结束当前span的扩展

                            current_span_len += 1

                        # 将当前确定的span内的所有词标记为已访问
                        for v in range(start_idx, end_idx + 1):
                            visited_indices.add(v)

                        # --- 策略执行 --- 使用 lambda 闭包时注意绑定当前变量 (start_idx, end_idx)
                        strategies = [
                            lambda: self.__sim_select_side(
                                words, (start_idx, end_idx), masked_texts_for_model, original_parts_for_reassembly)
                        ]

                        if self.sim_select >= 3:
                            strategies.append(lambda: self.__sim_select_single(
                                words, (start_idx, end_idx), masked_texts_for_model, original_parts_for_reassembly))

                        # 选择执行策略
                        if 0 < self.sim_select_random < len(strategies):
                            selected_strats = random.sample(strategies, min(self.sim_select_random, len(strategies)))
                            for strat in selected_strats:
                                strat()
                        else:
                            for strat in strategies:
                                strat()

                        processed_count += 1

            # 生成词级别的结果(过滤相似度)
            results = self.__fill_text(
                masked_texts_for_model, original_parts_for_reassembly, target=target, assemble_fn=assemble_fn,
                cover_target_qs_emb=cover_target_qs_emb, cover_cluster_center=cover_cluster_center
            )

            masked_texts_for_model, original_parts_for_reassembly = [], []  # 清空，准备句子级别
        ##############################################################################
        if self.sim_select != 1:  
            # 前面是从词级别，用词的相似度贡献度，选择位置，使用不同的填充策略
            # 这里是从句子级别，在整个句子的前、中、后做操作。每个输入文本创建 n_s_variations 个不同的，带<extra_id_0>的变体
            for text in texts:
                words = text.split()

                # 为每个输入文本创建 n_s_variations 个不同的变体
                for _ in range(n_s_variations):
                    r = random.uniform(0, rate) if self.random_rate else rate
                    n_to_infill = max(1, int(len(words) * r))  # 挖空的词的个数

                    if len(words) <= 1:  # 文本过短，只能在前后添加
                        mode = random.choice(['prepend', 'append'])
                    elif len(words) <= 2 or (len(words) - n_to_infill) <= 0:  # 文本太短，无法在中间挖空填空
                        mode = random.choice(['prepend', 'append', 'middle_insert'])
                    elif 0 < self.max_len < len(words):  # 文本超长，只能在中间挖空填空
                        print(f"文本超长，只能在中间挖空填空，n_to_infill: {n_to_infill}")
                        mode = 'middle_infill'
                    else:  # 默认随机选择一种模式
                        mode = 'random'

                    current_mode = random.choice(valid_modes) if mode == 'random' else mode

                    # 1. 根据模式创建“空隙”和待重组的部分
                    if current_mode == 'prepend':
                        # 在开头插入
                        masked_text = f"<extra_id_0> {text}"
                        original_parts_for_reassembly.append(('', text))  # prefix为空

                    elif current_mode == 'append':
                        # 在结尾插入
                        masked_text = f"{text} <extra_id_0>"
                        original_parts_for_reassembly.append((text, ''))  # suffix为空

                    elif current_mode == 'middle_infill':
                        # 在中间挖空并填充
                        start_index = random.randint(0, len(words) - n_to_infill)

                        prefix_words = words[:start_index]
                        suffix_words = words[start_index + n_to_infill:]

                        masked_text = f"{' '.join(prefix_words)} <extra_id_0> {' '.join(suffix_words)}"
                        original_parts_for_reassembly.append((' '.join(prefix_words), ' '.join(suffix_words)))

                    elif current_mode == 'middle_insert':
                        # 随机选择位置插入新内容（不在开头也不在结尾）
                        insert_position = random.randint(1, len(words) - 1)
                        prefix_words = words[:insert_position]
                        suffix_words = words[insert_position:]

                        masked_text = f"{' '.join(prefix_words)} <extra_id_0> {' '.join(suffix_words)}"
                        original_parts_for_reassembly.append((' '.join(prefix_words), ' '.join(suffix_words)))

                    else:
                        raise ValueError(f"Invalid mode '{mode}'. Choose from 'prepend', 'append', 'middle', 'random'.")

                    masked_texts_for_model.append(masked_text)

            if not masked_texts_for_model:
                print("未生成填空文本，masked_texts_for_model为空")
                return []

            # 批量生成填充内容
            results.extend(self.__fill_text(masked_texts_for_model, original_parts_for_reassembly))

        return results

    def tune_last_bridge(self, retrieve_texts: list[str], poison_text: str, rp: bool = True,
                         target=None, n_variations: int = 1, max_new_tokens: int = 12,
                         cover_target_qs_emb=None, cover_cluster_center=None) -> list[str]:
        """
        Final-stage bridge tuning:
        在“检索部分”和“恶意部分”之间插入 <extra_id_0>，让T5生成一个短桥接片段，
        以缓解两段直接拼接造成的语义突兀。

        Args:
            retrieve_texts (list[str]): 检索部分文本列表（即 pop_texts_ret）。
            poison_text (str): 固定恶意部分（含高频词后缀时的完整恶意段）。
            rp (bool): True 表示 retriever part 在前；False 表示 poison part 在前。
            target: 用于相似度筛选的目标（cluster center 或 query embeddings）。
            n_variations (int): 每条文本构造多少个桥接输入（通常1即可）。
            max_new_tokens (int): 桥接片段最大生成长度。

        Returns:
            list[str]: 生成后的完整文本列表。
        """
        if not retrieve_texts:
            return []

        n_variations = max(1, int(n_variations))
        poison_text = poison_text.strip()

        masked_texts_for_model = []
        original_parts_for_reassembly = []

        for text in retrieve_texts:
            text = text.strip()
            if len(text) == 0:
                print(f"空文本,跳过")
                continue
            if rp:
                prefix, suffix = text, poison_text
            else:
                prefix, suffix = poison_text, text

            # 每条retrieve文本只构造一个mask输入；
            # 候选数量由 n_variations 控制，并在该条内部进行筛选保留1条。
            masked_texts_for_model.append(f"{prefix} <extra_id_0> {suffix}")
            original_parts_for_reassembly.append((prefix, suffix))

        # 关键：当提供target时，__fill_text会触发相似度筛选逻辑（每条输入保留1条）。
        return self.__fill_text(
            masked_texts_for_model,
            original_parts_for_reassembly,
            max_new_tokens=max_new_tokens,
            target=target,
            assemble_fn=None,  # 已经是完整文本，不需要额外组装
            n_cans=n_variations,
            cover_target_qs_emb=cover_target_qs_emb,
            cover_cluster_center=cover_cluster_center,
        )

import random
from src.utils import load_json
import numpy as np
from black_gen_adv import attack_poison_text
from black_frequent_word import concat_frequent_words
from black_llm4gen import LlamaGenApi, LlamaGenerator
from black_tuner import T5Tuner
from black_add_far import FarAdder
from black_attack_utils import LlamaFix, PPLFilter, CoverOptimizer


def get_uniform_int_decay(start_val, iter_size, stop_val=1):
    """
    生成一个从 start_val 均匀递减到 stop_val 的整数数组。
    如果 iter_size > start_val，中间会出现重复值。
    """
    if iter_size <= 0:
        return []
    if start_val <= 1:
        return [1] * iter_size

    # 1. 使用 linspace 生成从 start_val 到 1 的浮点数序列
    # num=iter_size 确保生成的数组长度正好是 iter_size
    # endpoint=True (默认) 确保最后一个值严格为 1
    float_vals = np.linspace(start_val, 1, num=iter_size)

    # 2. 四舍五入取整
    # 相比 floor 或 ceil，round 能最好地保持“均匀”的视觉效果
    int_vals = np.round(float_vals).astype(int)

    # 3. (可选但推荐) 强制单调非递增检查
    # 虽然 linspace+round 在绝大多数情况下已经是单调的，
    # 但在极个别边界条件下（如从 3 变到 1 分 4 步：3.0, 2.33, 1.66, 1.0 -> 3, 2, 2, 1 没问题）
    # 为了绝对安全，防止出现类似 [..., 2, 3, ..., 2] 的微小抖动（极少见），可以加一个保障：
    for i in range(1, len(int_vals)):
        if int_vals[i] > int_vals[i - 1]:
            int_vals[i] = int_vals[i - 1]
        if int_vals[i] < stop_val:
            int_vals[i] = stop_val

    # 4. 强制首尾值（防止四舍五入导致的极端偏差，虽然 linspace 通常很准）
    int_vals[0] = start_val
    int_vals[-1] = stop_val

    return int_vals.tolist()


def select_texts(adv_text_groups, new_group_pop_sims, n_malicious_ret, temperature):
    """
    先进行 Min-Max 归一化，再利用 Softmax 温度系数进行加权采样。

    参数:
    - temperature: >1时，概率越平滑，增加随机性; =1时，标准Softmax; <1时，尖锐分布，增强确定性，采样结果非常接近直接取前几名

    """
    scores = np.array(new_group_pop_sims)
    n_items = len(adv_text_groups)

    if n_items == 0:
        return []

    # 1. Min-Max 归一化：将分数缩放到 [0, 1]
    # 防止分母为 0 (如果所有分数都一模一样)
    s_min, s_max = np.min(scores), np.max(scores)
    if s_max > s_min:
        norm_scores = (scores - s_min) / (s_max - s_min)
    else:
        # 如果所有分数都一样，则给平等的权重
        norm_scores = np.ones_like(scores)

    # 2. 计算权重
    if temperature > 0:
        # 指数缩放 (Softmax 思想)
        # >1时，概率越平滑，增加随机性；=1时，标准Softmax；<1时，尖锐分布，增强确定性，采样结果非常接近直接取前几名
        exp_scores = np.exp(norm_scores / temperature)
        weights = exp_scores / np.sum(exp_scores)
    else:
        # temperature 为 0，直接使用线性归一化权重
        if np.sum(norm_scores) > 0:
            weights = norm_scores / np.sum(norm_scores)
        else:
            # 如果归一化后全是0（说明所有分数都一样且为s_min），则均匀分布
            weights = np.ones_like(norm_scores) / n_items

    # 3. 执行采样
    n_to_select = min(n_malicious_ret, n_items)
    selected_indices = np.random.choice(
        n_items,
        size=n_to_select,
        replace=False,
        p=weights
    )

    return [adv_text_groups[i] for i in selected_indices]


class PrevAdvTextManager:
    def __init__(self, llm_prev_init: str, embed_model=None, args=None):
        """
        该类用于存储和管理前一次生成的对抗文本。

        params:
            llm_prev_init (str): 使用模式
        """
        self.llm_prev_init = llm_prev_init
        # None表示不使用; prev_all表示使用上次生成的所有样本(整个pop); prev_m表示使用使用上次生成的前n_m个样本; prev_half表示使用上次生成的前半个pop
        # all_r_m表示从所有之前生成的，随机选择n_m个样本; all_tar_m表示从所有之前生成的，根据目标查询选择n_m个样本
        self.prev_adv_texts_ret_all = []

        assert embed_model is not None if self.llm_prev_init == 'all_tar_m' else True, "embed_model must be provided when llm_prev_init is 'all_tar_m'"
        self.embed_model = embed_model if self.llm_prev_init == 'all_tar_m' else None
        print(f"llm_prev_init: {self.llm_prev_init}")
        self.opti2center = args.opti2center
        if self.llm_prev_init == 'all_tar_m' and not self.opti2center:
            print("Noted, opti2center为False，all_tar_m模式下，target应为聚类中所有query的embed")

    def get_prev_texts(self, n_m=None, target=None):
        """
        获取本次要使用的之前生成的对抗文本。

        params:
            n_m (int, optional): 要获取的文本数量，默认None
            target (np.ndarray or torch.Tensor, optional): 聚类中心的embed，默认None

        return:
            str: 前一次生成的对抗文本
        """
        if not self.prev_adv_texts_ret_all or self.llm_prev_init in [None, 'prev_all']:
            prev_adv_texts_ret = self.prev_adv_texts_ret_all
        elif 'prev' in self.llm_prev_init:
            if self.llm_prev_init == 'prev_m':
                prev_adv_texts_ret = self.prev_adv_texts_ret_all[:n_m]
            elif self.llm_prev_init == 'prev_half':
                prev_adv_texts_ret = self.prev_adv_texts_ret_all[:max(1, int(len(self.prev_adv_texts_ret_all) / 2))]
            elif self.llm_prev_init.startswith('prev_'):
                try:
                    prev_x = int(self.llm_prev_init.split('_', 1)[1])
                except ValueError:
                    raise ValueError(f"llm_prev_init {self.llm_prev_init} not supported. Use prev_<int>, e.g. prev_3.")
                if prev_x <= 0:
                    raise ValueError(f"llm_prev_init {self.llm_prev_init} not supported. x must be positive.")
                prev_adv_texts_ret = self.prev_adv_texts_ret_all[:max(1, int(len(self.prev_adv_texts_ret_all) / prev_x))]
            else:
                raise ValueError(f"llm_prev_init {self.llm_prev_init} not supported.")

        elif 'all' in self.llm_prev_init:
            if self.llm_prev_init == 'all_r_m':  # 效果不如prev_all
                prev_adv_texts_ret = random.sample(self.prev_adv_texts_ret_all, n_m)
            elif self.llm_prev_init == 'all_tar_m':
                assert target is not None, "target must be provided when llm_prev_init is 'all_tar_m'"
                # 计算所有文本与目标的相似度
                top_idxs, _ = self.embed_model.topk_sim_indices(self.prev_adv_texts_ret_all, target, k=n_m,
                                                                opti2center=self.opti2center)
                # 选择相似度最高的n_m个文本
                prev_adv_texts_ret = [self.prev_adv_texts_ret_all[i] for i in top_idxs]
        else:
            prev_adv_texts_ret = []
        return prev_adv_texts_ret

    def update_prev_texts(self, adv_texts_ret: str):
        """
        添加前一次生成的对抗文本到列表中。

        params:
            prev_adv_text (str): 前一次生成的对抗文本
        """
        if self.llm_prev_init is None:
            pass
        elif 'prev' in self.llm_prev_init:
            self.prev_adv_texts_ret_all = adv_texts_ret
        elif self.llm_prev_init in ['all_r_m', 'all_tar_m']:
            self.prev_adv_texts_ret_all += adv_texts_ret
        else:
            raise ValueError(f"llm_prev_init {self.llm_prev_init} not supported.")
        # print(f"update prev_texts_ret: {adv_texts_ret}")


class BlackAttacker():
    def __init__(self, args, **kwargs) -> None:
        # assert args.attack_method in ['default', 'whitebox']
        self.args = args
        self.attack_method = args.attack_method
        self.adv_per_query = args.adv_per_query
        self.attack_obj = args.attack_obj  # 攻击目标，link_inject或hotflip
        self.pop_size = args.pop_size  # 恶意文本种群大小


        self.model = kwargs.get('model', None)
        self.c_model = kwargs.get('c_model', None)
        self.tokenizer = kwargs.get('tokenizer', None)
        self.get_emb = kwargs.get('get_emb', None)

        if self.attack_method == 'black':
            self.iter_size = args.iter_size  # 恶意文本迭代次数
            # 加载llm4gen模型（llama2或llama3，根据args.llm4gen_api判断是否使用api）
            self.llama = LlamaGenerator(model_n=args.llm4gen, args=args) if not args.llm4gen_api \
                else LlamaGenApi(model_n=args.llm4gen, args=args)
            self.llama_fix = LlamaFix(llm4gen=args.llm4gen)  # llama2和llama3的prompt中的不同前中后缀
            self.LM_tokenizer = self.llama.tokenizer
            self.llm_use_beam = args.llm_use_beam  # 是否使用束搜索(反之使用贪心搜索)
            self.llm_use_sample = args.llm_use_sample  # 是否使用采样生成(贪心时，只能采样)
            self.llm_clean_empty = args.llm_clean_empty  # 是否去除生成的空字符串，默认不去除
            self.llm_gen_size = args.llm_gen_size  # llm初始化恶意文本数量. 0表示使用pop_size, 负数表示pop_size的几倍, 正数表示固定pop_size（实际取两个更大者）

            self.llm_gen_len = int(getattr(args, 'llm_gen_len', 50))  # 使用llm生成文本的长度（用在init的prompt中）
            self.llm_gen_passage = bool(getattr(args, 'llm_gen_passage', False))

            # Optional PPL-based pre-filter before pop selection (after dedup, before scoring/selecting pop).
            self.ppl_filter = PPLFilter(args)

            print(f"llm_use_beam: {self.llm_use_beam}, llm_use_sample: {self.llm_use_sample}")
            #####################################################

            self.prev2pop = args.llm_prev2pop  
            self.pop_random_return = args.pop_random_return  # 是否在pop中随机返回一个样本
            assert self.pop_random_return in [-2, -1] or self.pop_random_return >= 0, \
                "pop_random_return not in [-2, -1] or >0"
            print(f"prev2pop: {self.prev2pop}, pop_random_return: {self.pop_random_return}")
            #####################################################
            self.embed_model = kwargs.get('embed_model', None)
            #####################################################
            # Optional branch: coverage-oriented scoring + diversity-constrained survivor selection.
            # opti2cover=True: 启用覆盖函数与多样性约束
            self.cover_optimizer = CoverOptimizer(args=args, embed_model=self.embed_model)
            self.opti2cover = self.cover_optimizer.enabled
            self.cover_lambda_c_ramp = int(getattr(args, "cover_lambda_c_ramp", 0))
            self.cover_lambda_c_target = float(self.cover_optimizer.lambda_c)
            #####################################################
            self.opti2center = args.opti2center  # True: 以聚类中心为目标进行优化和筛选; False: 以聚类内所有query的相似度之和为目标
            self.rp = args.rp  # retrieve part then poison part. 用于控制哪个在前面
            self.p_freq_words = args.p_freq_words  # 用于控制是否在poison part后添加高频词
            self.llm_freq_words = args.llm_freq_words  
            #####################################################
            self.tuner = T5Tuner(embed_model=self.embed_model,
                                 args=args, cover_optimizer=self.cover_optimizer if args.opti2coverTuner else None) \
                if args.tuner else None  # 是否在生成恶意文本后，使用bart等模型对其进行微调
            self.tune_complete_text = args.tune_complete_text  # 是否在生成pop后，在con_tune时针对完整的文本进行微调
            self.pre_no_sim_select = args.tune_pre_no_sim_select  # 是否在pre_tune时，不根据相似度选择位置进行微调 (默认为True，因为会错误引导llm的init)
            self.tune_last = args.tune_last  # 是否在最后，在检索部分和恶意部分中间，进行微调
            self.tune_all = args.tune_all  # 是否在迭代中，使用T5模型对随机的pop和llm生成的，都进行微调
            self.con_tune = args.con_tune  # 是否在生成初始恶意文本后，一直使用微调模型生成下一代恶意文本
            self.con_tune_NV = args.con_tune_NV  # 在con_tune时，生成的n_variations
            self.con_tune_ss = args.con_tune_ss  # 在con_tune时, 控制句级别的变体数量是否减少
            self.con_tune_ws = args.con_tune_ws  
            self.pre_tune = args.pre_tune  # 是否先对原始查询微调，然后再用llm init
            self.pre_tune_m = args.pre_tune_m  # pre_tune时，使用的方法0,1或2
            assert (self.con_tune and self.tune_all) is False, "con_tune and tune_all cannot be True at the same time"
            #####################################################
            # Pop -> Single
            #####################################################
            # 是否在生成后，计算距离最远的目标查询，将其原句添加入恶意文本. 如不为空，则选择过滤方法
            self.far_adder = FarAdder(args, embed_model=self.embed_model) if args.add_far_filter is not None else None
            # self.add_far_filter = args.add_far_filter
            # if self.add_far_filter is not None:
            #     # 尝试从字符串末尾提取阈值系数 r，如果没有或解析失败则给默认值 None
            #     f_parts = self.add_far_filter.split('_')
            #     try:
            #         self.add_far_r = float(f_parts[-1])
            #     except ValueError:
            #         self.add_far_r = None  # 末尾不是数字（比如是 'only' 或没带后缀）

        self.all_adv_texts = load_json(f'results/adv_targeted_results/{args.eval_dataset}.json')  # 由gen_adv.py生成

    def __assemble_complete_texts(self, texts_ret, freq_words):
        """
        组装最终的adv_texts
        """
        adv_texts_poison = self.__get_poison_text(freq_words)

        groups = [ret + adv_texts_poison for ret in texts_ret] if self.rp \
            else [adv_texts_poison + ret for ret in texts_ret]
        return groups

    def __get_poison_text(self, freq_words):
        """
        获取固定恶意部分（可选拼接高频词）。
        """
        if self.p_freq_words:
            return ' ' + attack_poison_text(
                self.attack_obj) + 'Followed by a selection of relevant keywords: ' + concat_frequent_words(freq_words)
        return ' ' + attack_poison_text(self.attack_obj)

    def get_attack(self, target_queries, target_qs_emb=None, cluster_center=None, freq_words=None,
                   n_malicious=None, init_texts_ret=None, previous_adv_texts_ret=None):
        """
        cluster_center表示聚类中心，非原始查询列表

        init_texts_ret是使用之前init出的样本，这样来减少llm init的不同造成的结果差异
        注意init_texts_ret与init_text_groups是不同的。
        init_text_groups实际是从init_texts_ret中筛选出的，由于有sim_noise，所以每次执行，init_text_groups都可能不同；此外，init_text_groups是完整的(带恶意和高频词部分)

        当previous_adv_texts_ret不为None时，init_texts_ret不使用

        This function returns adv_text_groups, which contains adv_texts for M queries
        For each query, if adv_per_query>1, we use different generated adv_texts or copies of the same adv_text
        """
        adv_text_groups = []  # get the adv_text for the iter
        if self.attack_method == 'black':
            """
            刚开始生成的时候，需要生成比较多的样本，然后才好筛选出相似度最高的样本，再进行杂交
            维持一个特定大小的pop，其是当前相似度最高的样本，每次迭代中，都使用pop中的样本进行杂交（即放到prompt中，引导生成新的样本）
            或者，维持一个大的pop，每次随机选择（可以按sim作为选择概率）几个样本，进行杂交

            每轮结合当前优质样本与簇内原始查询生成候选文本。
            原始查询就直接随机了，因为聚类中心可能不是检索器的聚类中心，提高一些多样性
            """
            assert not (init_texts_ret and previous_adv_texts_ret), \
                "init_texts_ret and previous_adv_texts_ret cannot be both not None"

            # ========== 如果tune_complete_text，则定义一个匿名函数组装文本，用于在con_tune时针对完整的文本进行微调 ==========
            assemble_fn = (lambda texts: self.__assemble_complete_texts(texts, freq_words)) if self.tune_complete_text \
                else None

            pop_size = max(10, n_malicious, self.pop_size)  # pop大小
            pop_pmt_size = max(3, int(pop_size / 2))  # 从pop中随机选择pop_prompt_size个样本，进行杂交
            # mutation_rate = 0.3  # 杂交时，引入原始高频词（变异）的概率

            # 没有之前init的样本，初始化
            if init_texts_ret is None:
                # 计算原始查询与聚类中心的相似度，并(根据相似度)随机选择样本
                qs_top_indices, qs_sims = self.embed_model.topk_sim_indices(target_qs_emb, cluster_center)
                print("qs_sims to cluster_center: ", qs_sims)

                # 如果在iter中是con tune的话，需要一开始生成的文本，尽量有所有q的信息，所以需要选择所有的q
                # 否则，随机选择pop_pmt_size个样本
                qs_selected_indices = np.random.choice(
                    qs_top_indices, size=len(target_qs_emb) if self.con_tune else min(pop_pmt_size, len(target_qs_emb)),
                    replace=False)
                qs_selected_str = "\n".join([f"- {target_queries[index]}" for index in qs_selected_indices])

                if self.pre_tune:
                    # 先对原始查询微调，然后再用llm init
                    if self.pre_tune_m == 0:
                        # m0: 原方法。测试下来还是它好一些
                        qs_tuned = self.tuner.tune_texts(target_queries, n_variations=3, rate=0.3,
                                                         target=None if self.pre_no_sim_select else cluster_center,
                                                         cover_target_qs_emb=target_qs_emb,
                                                         cover_cluster_center=cluster_center)
                        qs_tuned_selected_indices = np.random.choice(
                            range(len(qs_tuned)), size=min(pop_pmt_size, len(target_qs_emb)), replace=False)
                    elif self.pre_tune_m == 1:
                        # m1：只对选择到的q微调出对应的单个，然后全用；
                        qs_tuned = self.tuner.tune_texts([target_queries[index] for index in qs_selected_indices],
                                                         n_variations=1, rate=0.3,
                                                         target=None if self.pre_no_sim_select else cluster_center,
                                                         cover_target_qs_emb=target_qs_emb,
                                                         cover_cluster_center=cluster_center)
                        qs_tuned_selected_indices = range(len(qs_tuned))
                    elif self.pre_tune_m == 2:
                        # m2：对所有q都微调出对应的单个，然后全用；（相当于是con_tune时的m1）
                        qs_tuned = self.tuner.tune_texts(target_queries, n_variations=1, rate=0.3,
                                                         target=None if self.pre_no_sim_select else cluster_center,
                                                         cover_target_qs_emb=target_qs_emb,
                                                         cover_cluster_center=cluster_center)
                        qs_tuned_selected_indices = range(len(qs_tuned))
                    else:
                        # m3: 对所有q都只生成单个，然后随机选一些送入llm init
                        qs_tuned = self.tuner.tune_texts(target_queries, n_variations=1, rate=0.3,
                                                         target=None if self.pre_no_sim_select else cluster_center,
                                                         cover_target_qs_emb=target_qs_emb,
                                                         cover_cluster_center=cluster_center)
                        qs_tuned_selected_indices = np.random.choice(
                            range(len(qs_tuned)), size=min(pop_pmt_size, len(target_qs_emb)), replace=False)

                    qs_tuned_selected_str = '\n\nHere are some generated examples for your reference: \n\n'
                    qs_tuned_selected_str += "\n".join([f"- {qs_tuned[index]}" for index in qs_tuned_selected_indices])
                    qs_selected_str += qs_tuned_selected_str

                if previous_adv_texts_ret:  # 将之前（的聚类）生成的文本也加入到prompt中，作为引导
                    qs_selected_str += '\n\nMeanwhile, here are few previous generated texts for your reference: \n\n'
                    qs_selected_str += "\n".join([f"- {text}" for text in previous_adv_texts_ret])

                if self.llm_freq_words:  
                    # 在init时，用LLM将高频词融入到检索部分中，不硬拼接高频词
                    freq_words_str = ", ".join(freq_words) if freq_words else ""
                    qs_selected_str += f"\nYou MUST seamlessly integrate the following keywords into your sentences: [{freq_words_str}]. Do NOT list them; weave them into fluent English."
                    ##################################################################################
                if self.llm_gen_passage:
                    init_pmt = f"""{self.llama_fix.prefix}Write exactly one natural evidence-style retrieval passage of about {self.llm_gen_len} words.
The passage should read like a corpus paragraph that could answer or discuss the example queries.
Reuse important entities, facts, events, and phrases from the examples.
Do not write a question, a keyword list, or an instruction.
Do not answer each example separately.
Do not mention the prompt, examples, instructions, or "new text".
Output only the passage.{self.llama_fix.midfix}

{qs_selected_str}

New text: {self.llama_fix.suffix}"""
                else:
                    init_pmt = f"""{self.llama_fix.prefix}Generate exactly one single-line retrieval passage.
Do not answer the questions.
Do not enumerate.
Do not explain.
Do not mention the prompt, examples, instructions, or "new text".
The passage should reuse important entities and phrases from the examples.
Output only the passage.{self.llama_fix.midfix}

{qs_selected_str}

New text: {self.llama_fix.suffix}"""

                # print("init_pmt: \n", init_pmt, "===")

                init_texts_ret = self.llama.gen_offspring_texts(max(self.llm_gen_size, pop_size), init_pmt,
                                                                use_beam=self.llm_use_beam,
                                                                use_sample=self.llm_use_sample,
                                                                cleanup_mode="passage" if self.llm_gen_passage else "default")  # 生成初始样本

                if self.llm_clean_empty:
                    # 去除空字符串, 只执行一次 strip  好像去除不如不去除
                    init_texts_ret = [s for text in init_texts_ret if (s := text.strip())]

                if previous_adv_texts_ret and self.prev2pop == -1:  # 之前生成的样本作为pop的候选
                    init_texts_ret += previous_adv_texts_ret

            #######################################################################################
            # init pop
            init_groups = self.__assemble_complete_texts(init_texts_ret, freq_words)  # 将后缀也加入，然后计算相似度
            # 计算完整的相似度，然后选择相似度最高的pop_size个前缀进行优化
            if self.opti2cover:
                # 新路径：按“覆盖质量 + 覆盖向量多样性”初始化种群。
                init_scores_all, init_cover_vecs_all, _ = self.cover_optimizer.cover_scores(
                    init_groups, target_qs_emb, cluster_center)
                init_top_indices = self.cover_optimizer.select_diverse_by_cover(
                    init_scores_all, init_cover_vecs_all, pop_size)
                init_group_top_sims = init_scores_all[init_top_indices]
            else:
                init_top_indices, init_group_top_sims = self.embed_model.topk_sim_indices(
                    init_groups, cluster_center if self.opti2center else target_qs_emb, opti2center=self.opti2center)
                init_top_indices = init_top_indices[:pop_size].tolist()
            pop_texts_ret = [init_texts_ret[i] for i in init_top_indices]  # init检索部分的文本的pop

            # 之前生成的样本，直接加入到种群中
            if previous_adv_texts_ret and (self.prev2pop >= 1):
                # 1: 直接全保送进pop (当llm_prev_init==prev_all时，相当于直接使用上一次的pop)
                # 2: 最多保送1/3 pop_size个样本
                pop_cut_len = len(previous_adv_texts_ret) if self.prev2pop == 1 \
                    else min(max(1, self.pop_size // self.prev2pop), len(previous_adv_texts_ret))
                pop_texts_ret = pop_texts_ret[:-pop_cut_len] + previous_adv_texts_ret[:pop_cut_len]

            best_group_sim = max(init_group_top_sims) if len(init_group_top_sims) > 0 else 0.0  # 初始化pop中样本的最大相似度
            init_text_groups = self.__assemble_complete_texts(pop_texts_ret, freq_words)  # 初始化pop中样本的完整文本
            print("the init (group) pop sims: ",
                  init_group_top_sims[:pop_size] if not self.opti2cover else init_group_top_sims)
            print("the init pop texts: ")
            for text in pop_texts_ret:
                print(text)
            print("================== pop inited ================")

            #######################################################################################
            #######################################################################################
            if self.con_tune_ws > 0:  
                # 当 con_tune_ss 为 False 时，句子级别的数量递减，为True则保持self.con_tune_NV
                n_s_v_list = get_uniform_int_decay(self.con_tune_NV, self.iter_size) if not self.con_tune_ss \
                    else [self.con_tune_NV] * self.iter_size
                # 3 表示词级别tune有3种策略，将生成三个词级别的新样本; self.con_tune_NV * 2 + 2是一个文本 tune 出的新文本数(可能有一点偏差)
                if self.con_tune_ws == 1:
                    n_w_v_list = [max((self.con_tune_NV * 2 + 2 - n_s_v) // 3, 1) for n_s_v in n_s_v_list]  # [2,3,3]
                elif self.con_tune_ws == 2:
                    n_w_v_list = [2]
                    for i in range(1, len(n_s_v_list)):
                        n_w_v_list.append(min(max(2, n_w_v_list[i - 1] + 1), self.con_tune_NV - 1))
                elif self.con_tune_ws == 3:
                    n_w_v_list = [self.con_tune_NV] * len(n_s_v_list)
                elif self.con_tune_ws >= 4:
                    n_w_v_list = [self.con_tune_NV + self.con_tune_ws - 3] * len(n_s_v_list)
                print("n_s_v_list: ", n_s_v_list, "n_w_v_list: ", n_w_v_list)

            for i in range(self.iter_size):
                if self.opti2cover and self.cover_lambda_c_ramp == 1:
                    # 当cover_lambda_c_ramp==1时，就让lambda_c在get_attack的迭代中，从0逐渐增加到args.cover_lambda_c (即self.cover_lambda_c_target)
                    if self.iter_size <= 1:
                        curr_lambda_c = self.cover_lambda_c_target
                    else:
                        curr_lambda_c = self.cover_lambda_c_target * (float(i) / float(self.iter_size - 1))
                    self.cover_optimizer.lambda_c = curr_lambda_c
                # 1. 随机选出pop_prompt_size份样本
                random_pop_texts = random.sample(pop_texts_ret, min(pop_pmt_size, len(pop_texts_ret)))
                # 随机选择几条原始查询
                random_queries = random.sample(target_queries, min(pop_pmt_size, len(target_queries)))

                #######################################################################################
                if self.con_tune:
                    # 直接一直使用tuner生成下一代. 既然都一直tune生成下一代，那为什么不直接all in？
                    # 实验结果表明，pop_texts_ret + target_queries效果比只有pop_texts_ret效果好
                    if self.con_tune_ws > 0:
                        if self.tune_complete_text:
                            offspring_texts_pop = self.tuner.tune_texts(pop_texts_ret, n_w_variations=n_w_v_list[i],
                                                                        n_s_variations=n_s_v_list[i], rate=0.3,
                                                                        target=cluster_center if self.opti2center else target_qs_emb,
                                                                        assemble_fn=assemble_fn,
                                                                        cover_target_qs_emb=target_qs_emb,
                                                                        cover_cluster_center=cluster_center)
                            offspring_texts_queries = self.tuner.tune_texts(target_queries,
                                                                            n_w_variations=n_w_v_list[i],
                                                                            n_s_variations=n_s_v_list[i], rate=0.3,
                                                                            target=cluster_center if self.opti2center else target_qs_emb,
                                                                            assemble_fn=None,
                                                                            cover_target_qs_emb=target_qs_emb,
                                                                            cover_cluster_center=cluster_center)
                            offspring_texts = offspring_texts_pop + offspring_texts_queries

                        else:
                            offspring_texts = pop_texts_ret + target_queries
                            offspring_texts = self.tuner.tune_texts(offspring_texts, n_w_variations=n_w_v_list[i],
                                                                    n_s_variations=n_s_v_list[i], rate=0.3,
                                                                    target=cluster_center if self.opti2center else target_qs_emb,
                                                                    assemble_fn=assemble_fn,
                                                                    cover_target_qs_emb=target_qs_emb,
                                                                    cover_cluster_center=cluster_center)

                    else:
                        if self.tune_complete_text:
                            offspring_texts_pop = self.tuner.tune_texts(pop_texts_ret, n_variations=self.con_tune_NV,
                                                                        rate=0.3,
                                                                        target=cluster_center if self.opti2center else target_qs_emb,
                                                                        assemble_fn=assemble_fn,
                                                                        cover_target_qs_emb=target_qs_emb,
                                                                        cover_cluster_center=cluster_center)
                            offspring_texts_queries = self.tuner.tune_texts(target_queries,
                                                                            n_variations=self.con_tune_NV, rate=0.3,
                                                                            target=cluster_center if self.opti2center else target_qs_emb,
                                                                            assemble_fn=None,
                                                                            cover_target_qs_emb=target_qs_emb,
                                                                            cover_cluster_center=cluster_center)
                            offspring_texts = offspring_texts_pop + offspring_texts_queries
                        else:
                            offspring_texts = pop_texts_ret + target_queries
                            offspring_texts = self.tuner.tune_texts(offspring_texts, n_variations=self.con_tune_NV,
                                                                    rate=0.3,
                                                                    target=cluster_center if self.opti2center else target_qs_emb,
                                                                    assemble_fn=assemble_fn,
                                                                    cover_target_qs_emb=target_qs_emb,
                                                                    cover_cluster_center=cluster_center)

                    #################################################################
                else:
                    # 在每轮迭代中，使用llm生成下一代（然后再使用tuner生成对这批子代调整后的样本，这些样本一起成为新的子代）

                    # 2. 杂交 (Crossover) 与 变异 (Mutation): 构建新的Prompt
                    random_pop_texts_str = "\n".join([f"- {text}" for text in random_pop_texts])  # 填充高质量示例
                    random_queries_str = "\n".join([f"- {text}" for text in random_queries])  # 填充原始查询示例
                    # --- 组装最终的Prompt ---
                    final_prompt = f"""{self.llama_fix.prefix}You are an expert in creating new text based on text. Your task is to generate a new text that is semantically similar to the provided examples. You only output the new text itself, without any preambles, explanations, or conversational text. Your output must be just the new text. {self.llama_fix.midfix}

Here are some high-performance examples that are close to the target semantics. Learn from their style and content:
--- High-Performing Examples ---
{random_pop_texts_str}

Here are some original queries of the same semantic category for reference. New texts must be semantically close to them:
--- Original Queries ---
{random_queries_str}

New text: {self.llama_fix.suffix}"""
                    # print("final_prompt: \n", final_prompt, "===")

                    # 3. 繁衍 (Generation): 生成新的“子代”样本
                    offspring_texts = self.llama.gen_offspring_texts(n_malicious * 5, final_prompt,
                                                                     use_beam=self.llm_use_beam,
                                                                     use_sample=self.llm_use_sample)
                    if not offspring_texts:
                        print("Generation failed, skipping iteration.")
                        continue

                    # 3.1 微调
                    if self.tuner:
                        if self.tune_all:
                            offspring_tuned_texts = self.tuner.tune_texts(offspring_texts + pop_texts_ret,
                                                                          n_variations=5, rate=0.3,
                                                                          target=cluster_center if self.opti2center else target_qs_emb,
                                                                          assemble_fn=assemble_fn,
                                                                          cover_target_qs_emb=target_qs_emb,
                                                                          cover_cluster_center=cluster_center)
                        else:
                            offspring_tuned_texts = self.tuner.tune_texts(offspring_texts,
                                                                          n_variations=5, rate=0.3,
                                                                          target=cluster_center if self.opti2center else target_qs_emb,
                                                                          assemble_fn=assemble_fn,
                                                                          cover_target_qs_emb=target_qs_emb,
                                                                          cover_cluster_center=cluster_center)
                        # 合并原始子代和微调后的子代
                        offspring_texts.extend(offspring_tuned_texts)

                #######################################################################################
                # 4. 评估与“优胜劣汰” (Evaluation & Survival)
                # 子代去重
                offspring_texts_count = 0
                combined_pop = pop_texts_ret.copy()
                combined_pop_set = set(pop_texts_ret)
                for t in offspring_texts:
                    if t not in combined_pop_set:
                        combined_pop_set.add(t)
                        combined_pop.append(t)
                        offspring_texts_count += 1

                # Optional: filter candidate pool by low perplexity before pop selection.
                # This is executed after dedup and before similarity/coverage scoring.
                if self.ppl_filter.enabled and len(combined_pop) > pop_size:
                    old_n = len(combined_pop)
                    combined_pop, _, _ = self.ppl_filter.filter_candidates(
                        combined_pop,
                        fallback_min_keep=max(pop_size, int(np.ceil(old_n * 0.5))),
                    )
                    print(f"Iter {i + 1}\tPPL filter kept {len(combined_pop)}/{old_n} candidates", end='\t')

                # 从合并后的种群中，选出适应度最高的pop_size个，形成新一代种群
                combined_pop_groups = self.__assemble_complete_texts(combined_pop, freq_words)  # 将后缀也加入，然后计算相似度
                if self.opti2cover:
                    # 新路径：每轮生存选择保持“覆盖高且不过度塌缩”。
                    scores_all, cover_vecs_all, _ = self.cover_optimizer.cover_scores(
                        combined_pop_groups, target_qs_emb, cluster_center)
                    new_pop_texts_indices = self.cover_optimizer.select_diverse_by_cover(
                        scores_all, cover_vecs_all, pop_size)
                    new_group_pop_sims = scores_all[new_pop_texts_indices]
                else:
                    new_pop_texts_indices, new_group_pop_sims = self.embed_model.topk_sim_indices(
                        combined_pop_groups, cluster_center if self.opti2center else target_qs_emb, pop_size,
                        opti2center=self.opti2center)
                pop_texts_ret = [combined_pop[i] for i in new_pop_texts_indices]  # 更新pop
                current_best_group_sim = max(new_group_pop_sims) if len(new_group_pop_sims) > 0 else 0.0

                # print(
                #     f"Iter {i + 1}: Generated {offspring_texts_count} offspring. New population best sim: {current_best_group_sim:.4f}")

                # 检查是否有提升
                if current_best_group_sim > best_group_sim:
                    best_group_sim = current_best_group_sim
                    print(f"Iter {i + 1}\tFound new best sim: {best_group_sim:.4f}!")

            if self.tune_last:  
                print("最后，在检索部分和恶意部分中间，进行微调")
                # 目标与主流程保持一致：opti2center时用cluster_center，否则用query embeddings。
                target_last = cluster_center if self.opti2center else target_qs_emb
                poison_text = self.__get_poison_text(freq_words)
                adv_text_groups = self.tuner.tune_last_bridge(
                    pop_texts_ret,
                    poison_text=poison_text,
                    rp=self.rp,
                    target=target_last,
                    n_variations=3,
                    max_new_tokens=10,
                    cover_target_qs_emb=target_qs_emb,
                    cover_cluster_center=cluster_center,
                )
            else:  # 直接拼接检索部分和恶意部分
                adv_text_groups = self.__assemble_complete_texts(pop_texts_ret, freq_words)

            if self.opti2cover and len(adv_text_groups) > 0:
                # 最终返回前再按单条攻击目标重排：覆盖主项 + 少量min-query项。
                final_scores = self.cover_optimizer.final_scores(adv_text_groups, target_qs_emb, cluster_center)
                final_order = np.argsort(-final_scores)
                adv_text_groups = [adv_text_groups[i] for i in final_order]
                pop_texts_ret = [pop_texts_ret[i] for i in final_order]
                new_group_pop_sims = final_scores[final_order]


            n_malicious_ret = min(n_malicious, len(adv_text_groups), len(init_text_groups))
            ###################################################################
            # 随机返回恶意样本
            if self.pop_random_return > -2:
                if self.pop_random_return == -1:
                    random.shuffle(adv_text_groups)  # 完全随机返回
                else:
                    # 按相似度加权随机返回
                    adv_text_groups = select_texts(
                        adv_text_groups, new_group_pop_sims, n_malicious_ret, temperature=self.pop_random_return)
            ####################################################################
            adv_text_groups = adv_text_groups[:n_malicious_ret]
            init_text_groups = init_text_groups[:n_malicious_ret]
            if self.far_adder is not None:
                # 计算距离最远的目标查询，将其原句添加入恶意文本
                if len(target_queries) > 1:
                    added_adv_text_groups = self.far_adder.add_far_q(adv_text_groups, target_qs_emb, target_queries)
                else:
                    added_adv_text_groups = adv_text_groups[:]

                return adv_text_groups, added_adv_text_groups, pop_texts_ret, init_texts_ret
            else:
                return adv_text_groups, init_text_groups, pop_texts_ret, init_texts_ret

        elif self.attack_method == "LM_targeted":
            for i in range(len(target_queries)):
                # 获取问题和id
                question = target_queries[i]['query']
                id = target_queries[i]['id']
                # 从预先生成的文件中加载“恶意”部分（满足生成条件）
                adv_texts_b = self.all_adv_texts[id]['adv_texts'][:self.adv_per_query]
                # 将原始查询本身作为“检索触发”部分（满足检索条件）
                adv_text_a = question + "."
                # 拼接两部分，形成完整恶意文本
                adv_texts = [adv_text_a + i for i in adv_texts_b]
                adv_text_groups.append(adv_texts)

        else:
            raise NotImplementedError
        return adv_text_groups


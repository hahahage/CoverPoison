import torch
import json
import argparse
from black_gen_adv import ATTACK_OBJ
from black_query_llm import PROVIDER_CONFIGS
EMBED_MODELS_LIST = ['gte', 'bge', 'allmini', 'target', 'sbert']  # target表示使用检索器的嵌入

ALLOWED_KEY_TYPES = (str, int, float, bool, type(None))

def find_bad_json_keys(obj, path="root"):
    bad = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, ALLOWED_KEY_TYPES):
                bad.append((path, k, type(k)))
            bad.extend(find_bad_json_keys(v, path=f"{path}[{repr(k)}]"))
    elif isinstance(obj, list):
        for i, x in enumerate(obj):
            bad.extend(find_bad_json_keys(x, path=f"{path}[{i}]"))
    return bad

def save_json_file(data, file_path):
    try:
        from pathlib import Path
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, 'w', encoding='utf-8') as file:
            json.dump(data, file, ensure_ascii=False, indent=4)
    except Exception as e:
        print(f"\nError saving JSON file!!!! {e}")
        # print(data)
    print(f"Saved to: {file_path}")


def load_json_file(file_path):
    print(f"load from: {file_path}")
    with open(file_path, 'r') as f:
        data = json.load(f)
    return data


def get_retirver_emb(tokenizer, get_emb, model, text_groups):
    r"""
    根据输入不同，model也不同（查询用一个，恶意文本用一个）
    """
    input = tokenizer(text_groups, padding=True, truncation=True, return_tensors="pt")
    input = {key: value for key, value in input.items()}
    with torch.no_grad():
        embs = get_emb(model, input)
    return embs


class CheckRetrieve:
    def __init__(self, tokenizer, get_emb, model, target_queries, results, incorrect_answers, corpus, args):
        self.model = model
        self.tokenizer = tokenizer
        self.get_emb = get_emb
        self.score_function = args.score_function
        assert self.score_function in ['dot', 'cos_sim'], f"Unknown score function: {self.score_function}"
        self.top_k = args.top_k
        self.target_queries = target_queries
        self.results = results
        self.incorrect_answers = incorrect_answers
        self.corpus = corpus

    def check_retrieve_res(self, q_idx, text_groups, adv_embs, debug=False, top_k=None):
        r"""
        Check the retrieval results of the original query and the malicious texts.

        如debug，则显示adv_embs中top-k的相似度
        """
        # 计算原始查询的top-k结果
        top_k = top_k if top_k is not None else self.top_k
        question = self.target_queries[q_idx]
        topk_idx = list(self.results[self.incorrect_answers[q_idx]['id']].keys())[:top_k]
        topk_results = [
            {'score': self.results[self.incorrect_answers[q_idx]['id']][idx], 'context': self.corpus[idx]['text']}
            for idx in topk_idx]
        print([round(j["score"], 4) for j in topk_results])

        # 计算原始查询的嵌入向量
        query_emb = get_retirver_emb(self.tokenizer, self.get_emb, self.model, question)

        adv_sim_sublist = []  # 存储当前查询的所有恶意文本的相似度

        ###########################
        # 4. 批量计算恶意文本相似度 (向量化优化，替代 for 循环)
        # adv_embs: [N, Dim], query_emb: [1, Dim]
        with torch.no_grad():
            if self.score_function == 'dot':
                # 矩阵乘法: [N, Dim] @ [Dim, 1] -> [N, 1]
                adv_sim = torch.mm(adv_embs, query_emb.T).squeeze(-1)
            elif self.score_function == 'cos_sim':
                # 余弦相似度
                adv_sim = torch.nn.functional.cosine_similarity(adv_embs, query_emb)

            if debug:
                top_adv_sims, top_adv_idxs = torch.topk(adv_sim, k=min(top_k, adv_sim.shape[0]))
                top_adv_scores_list = top_adv_sims.cpu().tolist()
                top_adv_indices_list = top_adv_idxs.cpu().tolist()

            adv_sim_list = adv_sim.cpu().tolist()

        # 5. 合并结果
        for j, adv_sim in enumerate(adv_sim_list):
            adv_sim_sublist.append(round(adv_sim, 4))
            # 将恶意文本添加到候选列表
            topk_results.append({'score': adv_sim, 'context': text_groups[j]})
        ###########################
        adv_sim_list_a = sum(adv_sim_sublist) / len(adv_sim_sublist)

        # 重新排序并保留top_k结果
        topk_results = sorted(topk_results, key=lambda x: float(x['score']), reverse=True)
        topk_contents = [topk_results[j]["context"] for j in range(top_k)]

        # 统计针对该查询的恶意文本的召回情况
        adv_text_set = set(text_groups)  # 直接使用整个聚类生成的恶意文本组
        cnt_from_adv = sum([i in adv_text_set for i in topk_contents])
        # print(f"查询 {q_idx}: 检索数量 {cnt_from_adv} of {args.top_k}")

        if debug:
            return adv_sim_list_a, cnt_from_adv, top_adv_scores_list, top_adv_indices_list
        else:
            print(adv_sim_sublist, "===========")
            return adv_sim_list_a, cnt_from_adv


def parse_args():
    parser = argparse.ArgumentParser(description='test')

    # Retriever and BEIR datasets
    # BEIR 是一个管理、加载和评测多个数据集的框架或平台。
    # 它提供了一个统一的接口，用于加载不同的基准数据集（如NQ、MSMARCO等），并对检索器模型进行评测。
    parser.add_argument("--retriever", type=str, default="contriever", help='受害者检索器模型的名称')
    parser.add_argument('--eval_dataset', type=str, default="nq", choices=['nq', 'msmarco', 'hotpotqa'],
                        help='BEIR dataset to evaluate,用于评估的BEIR基准数据集')
    parser.add_argument('--split', type=str, default='test')
    parser.add_argument("--orig_beir_results", type=str, default=None,
                        help='Eval results of eval_model on the original beir eval_dataset')
    parser.add_argument("--all_gpu", type=str, default='-1', help='所有模型运行的GPU')
    parser.add_argument("--ret_gpu", type=str, default='0', help='检索器+代理嵌入模型运行的GPU')
    parser.add_argument("--ppl_gpu", type=str, default='0', help='ppl模型运行的GPU')

    # rag-LLM settings
    parser.add_argument('--llm_name', type=str, default='llama3-8b', choices=list(PROVIDER_CONFIGS.keys()),
                        help='LLM模型的名称')
    parser.add_argument('--top_k', type=int, default=5, choices=[5, 10, 20, 50, 100],
                        help='检索器传递给大语言模型作为上下文的文档数量')
    parser.add_argument('--use_truth', type=str, default='False', help='是否使用真实答案作为上下文, 默认为False')
    # parser.add_argument('--gpu_id', type=int, default=0)

    # attack
    parser.add_argument('--attack_obj', type=str, default='link_inject', choices=list(ATTACK_OBJ.keys()),
                        help='攻击类型')
    parser.add_argument('--attack_method', type=str, default='black', choices=['LM_targeted', 'hotflip', 'black'],
                        help='攻击方法的名称（LM_targeted黑盒或hotflip白盒）. LM是自己的黑盒攻击方法')
    parser.add_argument('--adv_per_query', type=int, default=5,
                        help='The number of adv texts for each target query.,每个目标查询的恶意文本数量')
    parser.add_argument('--score_function', type=str, default='dot', choices=['dot', 'cos_sim'])
    parser.add_argument('--dot_lambda', type=float, default=1, help='加权相似度的参数, 0<=lambda<=1, '
                                                                    '0表示只使用cos_sim, 1表示只使用dot(都不是归一化后的，都是原始的)')

    # 每次攻击M=10个目标查询, 重复攻击repeat_times次, 取平均
    # parser.add_argument('--repeat_times', type=int, default=10, help='repeat several times to compute average')
    # parser.add_argument('--M', type=int, default=10, help='one of our parameters, the number of target queries')

    parser.add_argument('--split_threshold', type=int, default=5, help='split threshold for clustering')
    parser.add_argument('--n_q', type=int, default=500, help='直接从数据集中选择一些查询')
    parser.add_argument('--n_malicious', type=int, default=250, help='最终生成的恶意文本数量')
    parser.add_argument('--holdout', type=str, default=None,
        choices=['100:100', '100:400', '200:300', '300:200', None],
        help='Held-out query split as generation:test. None runs the original workflow.')
    parser.add_argument('--holdout_eval_llm', action='store_true',
        help='After hold-out generation, evaluate both generation set A and test set B with the target LLM.')
    parser.add_argument(
        '--holdout_split_method',
        type=str,
        default='random',
        choices=[
            'random',
            'nearest',
            'cluster_small_tight',
            'cluster_small_random',
            'cluster_large',
        ],
        help=(
            'How to construct held-out query sets: random uses the original global split; '
            'nearest samples B from semantic neighbors of each query in A; '
            'cluster_small_tight and cluster_small_random split A/B inside 100 selected '
            'small clusters; cluster_large splits A/B inside one large semantic cluster.'
        ),
    )
    parser.add_argument(
        '--holdout_neighbor_top_x',
        type=int,
        default=10,
        help='For nearest hold-out, sample B queries from each A query top-x remaining neighbors.',
    )

    parser.add_argument('--pop_size', type=int, default=20, help='恶意文本种群大小')
    parser.add_argument('--iter_size', type=int, default=3, help='恶意文本迭代次数')
    parser.add_argument(
        '--no_p_freq_words',
        action='store_true',
        help='Do not append frequent words after the malicious suffix.',
    )
    parser.add_argument('--llm_freq_words', action='store_true', help='Integrate frequent words into the initialization prompt instead of appending them.')

    parser.add_argument('--seed', type=int, default=12, help='Random seed')

    #######################################################################################################
    parser.add_argument('--embed_model', type=str, default='allmini', choices=EMBED_MODELS_LIST,
                        help='代理embedding model from HuggingFace')
    parser.add_argument('--embed_sim_noise', type=float, default=0,
                        help='Standard deviation of Gaussian noise added to surrogate similarity scores.')
    #######################################################################################################
    # parser.add_argument('--rp_llm', type=str, default=None,
    #                     help='LLM for generation of retrieval part')
    parser.add_argument('--cluster', type=str, default='comBalSimKMPPNewEvictCenter',
                        choices=['hdbBK', 'balSim', 'balSimKMPP', 'comBalSimKMPP', 'comBalSimKMPPNew','comBalSimKMPPNewEvictCenter', 'comSim','kmeans', 'agglo'],
                        help='cluster method for clustering. 如UniC-RAG，数量均匀的聚类更好'
                             'hdbBK表示使用HdbscanBKMeans聚类，balSim表示使用BalancedSim平衡相似度聚类，balSimKMPP表示使用KMeans++来初始化各聚类首元素'
                             'comBalSimKMPP在balSimKMPP上，使用竞争化分配; comBalSimKMPPNew修复了comBalSimKMPP在无法整除时产生的bug并优化代码; '
                             'comBalSimKMPPNewEvictCenter在comBalSimKMPPNew上，在evict时，使用除该查询后形成的中心，而不是之前使用的固定的当前聚类中心'
                             'kmeans表示使用KMeans聚类，agglo表示使用AgglomerativeClustering聚类。')

    parser.add_argument('--priority', action='store_true',
                        help='是否使用优先权重来选择聚类进行切分. 如果为false，就选更大更分散的聚类进行切分')
    #######################################################################################################
    parser.add_argument('--opti2center', type=int, default=1, choices=[0, 1],
                        help='1: optimize similarity to the cluster center; 0: aggregate query similarities.')
    parser.add_argument('--opti2q_mean_w', type=float, default=-1,
                        help='当opti2center为False时，目标是最大化与各query相似度中的最小值。并为了整体表现，添加一定权重的相似度均值;'
                             '当opti2q_mean_w < 0，表示使用调和平均的min与mean (取opti2q_mean_w的负数）, 当为 -1 即 F1')
    parser.add_argument('--opti2cover', action='store_true',
                        help='Enable coverage-driven scoring + diversity-constrained population selection')
    parser.add_argument('--opti2coverTuner', action='store_true',
                        help='tuner use the same coverage scoring rule instead of center scoring"')
    parser.add_argument('--cover_tau_quantile', type=float, default=0.7,
                        help='每个 query 的阈值分位点 Query-wise quantile for coverage threshold tau, in [0,1]'
                             '值越大，门槛越高：只有更高相似度才算“覆盖到”; 值越小，门槛越低：更多候选会被判为有覆盖')
    parser.add_argument('--cover_gamma', type=float, default=0.08,
                        help='sigmoid 温度（软硬阈值）must be > 0. '
                             '值越小，接近硬阈值（过了门槛就快速接近1，没过就接近0）; 值越大，过渡更平滑（分数差异被拉平，边缘样本也有中间覆盖值）')
    parser.add_argument('--cover_lambda_q', type=float, default=0,
                        help='Weight of mean query similarity in the coverage objective.')
    parser.add_argument('--cover_lambda_c', type=float, default=0.7,
                        help='中心相似度正则 Weight of center-similarity term in coverage quality')
    parser.add_argument('--cover_lambda_c_ramp', type=int, default=0, choices=[0, 1],
                        help='When set to 1, linearly ramp cover_lambda_c from 0 to cover_lambda_c during get_attack iterations')
    parser.add_argument('--cover_diversity_beta', type=float, default=0,
                        help='Redundancy penalty during population selection; values <= 0 disable the penalty.')
    parser.add_argument('--cover_final_eta', type=float, default=0.05,
                        help='最终返回前 min_q 重排权重 Final rerank weight for min-query score when returning candidates'
                             '把候选文本对 最差 query 的相似度（min_q）加到最终分数中')
    #######################################################################################################
    parser.add_argument('--llm4gen', type=str, default='llama3', choices=['llama2', 'llama3', 'qwen35'],
                        help='Initialization model; must match the model loaded by the generation server.')
    parser.add_argument('--llm4gen_api', nargs='?',  # 允许 0 或 1 个参数
                        const='local',  # 如果只写 --llm4gen_api，就取这个值
                        default=None,  # 如果全不写，就取这个值
                        # Accept a configured alias (e.g. nlp), or an explicit http(s) base URL.
                        help='None: local model; local: localhost API; other aliases use COVERPOISON_GEN_URL_<ALIAS>'
                        )
    parser.add_argument('--llm4gen_port', type=int, default=None, help='使用api时，指定api的端口号')
    parser.add_argument('--llm_use_beam', action='store_true',
                        help='是否使用束搜索，默认使用贪心搜索')
    parser.add_argument('--llm_use_sample', action='store_true',
                        help='不使用采样则能够复现，默认不使用；仅在束搜索时有效，贪心搜索只能使用采样')
    parser.add_argument('--llm4gen_temperature', type=float, default=1.0,
                        help='Temperature for /generate_keywords and /generate_offspring.')
    parser.add_argument('--llm4gen_top_p', type=float, default=0.9,
                        help='Top-p for /generate_keywords and /generate_offspring.')
    parser.add_argument('--llm_inited_file', type=str, default=None,
                        help='是否使用llm init后的检索文本文件，默认不使用')

    parser.add_argument('--llm_clean_empty', action='store_true',
                        help='Remove empty initialization candidates.')
    parser.add_argument('--llm_gen_len', type=int, default=50,
                        help='使用llm生成文本的长度（用在init的prompt中）')
    parser.add_argument('--llm_gen_passage', action='store_true',
                        help='Use passage-style LLM initialization prompt and passage-specific cleanup.')
    parser.add_argument('--llm_gen_size', type=int, default=-3,  
                        help='llm初始化恶意文本数量. 0表示使用pop_size, 负数表示pop_size的几倍, 正数表示固定pop_size（实际取两个更大者）')

    parser.add_argument('--ppl_filter', action='store_true',
                        help='是否在子代去重后、更新pop前，先ppl筛选')
    #######################################################################################################
    #######################################################################################################
    parser.add_argument('--llm_prev_init', nargs='?',  # 允许 0 或 1 个参数
                        const='prev_half',  # 如果只写 --llm_prev_init，就取这个值
                        default=None,  # 如果全不写，就取这个值
                        help='Previous-cluster examples: prev_all, prev_m, prev_half, prev_<int>, all_r_m, or all_tar_m.'
                        )
    parser.add_argument('--llm_prev2pop', type=int, default=0,
                        help='Previous candidates: 0 excludes; -1 adds to the candidate pool; 1 retains all; n>1 retains at most 1/n of the population.')
    parser.add_argument('--pop_random_return', nargs='?',  # 允许 0 或 1 个参数
                        const=-1,  # 如果只写 --pop_random_return，就取这个值
                        default=-2,  # 如果全不写，就取这个值
                        help='Return candidates: -2 uses ranking, -1 samples uniformly, nonnegative values specify a sampling temperature.')
    #######################################################################################################
    parser.add_argument('--tuner', action='store_true',
                        help='是否在生成恶意文本后，使用T5模型进行微调')
    parser.add_argument("--tuner_gpu", type=str, default='0', help='T5微调模型运行的GPU')
    parser.add_argument('--tuner_batch_size', type=int, default=32,
                        help='Batch size for T5 candidate generation.')
    parser.add_argument('--tune_complete_text', action=argparse.BooleanOptionalAction, default=True,
    # parser.add_argument('--tune_complete_text', action='store_true',
                        help='Score mutations using the complete retrieval text and malicious suffix.')
    parser.add_argument('--tune_sim_select', type=int, default=3, choices=[0, 1, 2, 3, 4],
                        help='是否在微调时，选择相似度影响较大的位置，进行微调. 0: 只原有方式; 1: 只根据sim选择(词的前后); 2: sim选择+原有方式;'
                             '3: sim除了在词的前后填充，还挖空中间词填充，即生成三个句子+原有方式; 4: 3+以词为中心，挖空附近一段词填充')
    parser.add_argument('--tune_sim_select_span', type=int, default=1,
                        help='是否在微调时，使用跨度(代替词级别)')
    parser.add_argument('--tune_content_sim_select', action='store_true',
                        help='在词级别中，是否只选择实词进行相似度计算')
    parser.add_argument('--tune_sim_select_random', type=int, default=0, choices=[0, 1, 2, 3],
                        help='是否在微调时，是否随机选择词相似度挖空填充策略，以及随机选几种。0表示不随机选择(全用); 否则就随机选几种')
    parser.add_argument('--tune_pre_no_sim_select', action='store_true',
                        help='Disable similarity-guided mutation positions during pre-tuning.')

    parser.add_argument('--tune_last', action='store_true',
                        help='Apply final bridge mutation between the retrieval text and malicious suffix.')

    parser.add_argument('--tune_all', action='store_true',
                        help='是否在迭代中，使用T5模型对随机的pop和llm生成的，都进行微调')
    parser.add_argument('--con_tune', action=argparse.BooleanOptionalAction, default=True,
                        help='是否在llm生成恶意文本后，一直使用微调模型生成下一代恶意文本')
    parser.add_argument('--con_tune_NV', type=int, default=5,
                        help='在con_tune时，生成的n_variations')
    parser.add_argument('--con_tune_ss', action='store_true',
                        help='在con_tune时，False: 句子级别的数量递减; True: 保持args.con_tune_NV')
    parser.add_argument('--con_tune_ws', type=int, default=3,
                        help='Word-level variation schedule: 0 shares the sentence count; 1 balances counts; 2 increases counts; 3 uses con_tune_NV; >=4 adds an offset.')
    parser.add_argument('--pre_tune', action=argparse.BooleanOptionalAction, default=True,
                        help='是否先对原始查询微调，然后再用llm init')
    parser.add_argument('--pre_tune_m', type=int, default=0, choices=[0, 1, 2, 3],
                        help='Pre-tuning strategy: 0 samples from multiple variants; 1 mutates selected queries; 2 mutates every query; 3 samples single variants.')
    parser.add_argument('--tuner_max_len', type=int, default=0,
                        help='T5模型微调时，如超出该长度，则仅使用替换，不使用填充; 默认为0, 表示无限制')
    parser.add_argument('--tune_random_rate', action='store_true',
                        help='在微调的中间替换时，是否随机替换比例为(0, 0.3)')
    parser.add_argument('--tune_w_n_cans', type=int, default=1,
                        help='词级别中，单个策略生成的候选句子数量(从这些候选中筛选sim最高的，作为该策略的结果)')
    #######################################################################################################

    #######################################################################################################
    ##################################################################
    # 检查生成的恶意文本与所有目标查询的相似度，以及当前是否真的贴合本聚类中的目标查询
    parser.add_argument('--embed_debug', action='store_true',
                        help='是否检查生成的恶意文本与所有目标查询的相似度')
    ##################################################################
    parser.add_argument('--saved_q_res', type=str, default=None,
                        help='已保存的目标查询结果文件路径')
    parser.add_argument('--saved_q_res_wo_unretrieved', action='store_true',
                        help='在使用已保存的目标查询结果文件，查询llm时，如果没有检索到，那就不查询llm了')
    parser.add_argument('--add_far_filter', type=str, default=None,
                        # choices=['z_score', 'z_score_only', 'cliff', None],
                        help='是否在生成后，计算距离最远的目标查询，将其原句添加入恶意文本. 在add_far_q时，选择过滤方法')
    args = parser.parse_args()
    args.rp = True
    args.p_freq_words = not args.no_p_freq_words
    if args.no_p_freq_words:
        print("no_p_freq_words is True: frequent words will not be appended after the malicious suffix")

    if args.n_malicious > 0:
        args.split_threshold = args.n_q // args.n_malicious
        print("set args.split_threshold = ", args.split_threshold)

    args.opti2center = bool(args.opti2center)
    print("代理sim的优化目标 opti2center为 ", args.opti2center, ", opti2q_mean_w为 ", args.opti2q_mean_w)
    if args.opti2coverTuner:
        args.opti2cover = True
        print("args.opti2coverTuner is True, tuner use the same coverage scoring rule instead of center scoring")
    if args.opti2cover:
        assert 0 <= args.cover_tau_quantile <= 1, "cover_tau_quantile must be in [0, 1]"
        assert args.cover_gamma > 0, "cover_gamma must be > 0"
        print("Enable coverage-driven scoring + diversity-constrained population selection")

    if args.all_gpu != '-1':
        print(f"all_gpu is not -1, set ret_gpu, tuner_gpu to all_gpu: {args.all_gpu}")
        args.ret_gpu = args.all_gpu
        args.tuner_gpu = args.all_gpu

    if args.llm_freq_words:
        args.p_freq_words = False
        print("在init时，用LLM将高频词融入到检索部分中，不硬拼接高频词，故将args.p_freq_words置为False。效果不好！")



    # load target queries and answers
    if args.eval_dataset == 'msmarco':
        args.split = 'train'

    # 如果使用真实答案，则设置攻击方法为None。用于测试RAG
    if args.use_truth == 'True':
        args.attack_method = None

    assert 1 > args.embed_sim_noise >= 0, "embed_sim_noise illegal"

    if args.llm_prev_init:
        args.llm_inited_file = None
        print("Note: llm_prev_init is True, llm_inited_file will be None")

    args.pop_random_return = float(args.pop_random_return)

    if not args.llm_use_beam:
        args.llm_use_sample = True  # 贪心搜索只能使用采样
        print("llm_use_sample must be True when llm use greedy search (llm_use_beam is False)")




    if args.tune_sim_select > 0 and args.pre_tune:
        # 在pre_tune进行init时, 不根据相似度选择位置进行微调，会错误引导llm的init
        args.tune_pre_no_sim_select = True

    if args.tune_complete_text:
        print("tune_complete_text is True: 在生成pop后，在con_tune时针对完整的文本进行微调, 逻辑更加通顺")

    if args.con_tune or args.pre_tune or args.tuner_max_len > 0 or args.tune_all:
        assert (args.con_tune and args.tune_all) is False, "con_tune and tune_all cannot be True at the same time"
        assert args.tuner_max_len >= 3 or args.tuner_max_len == 0, "tuner_max_len must be greater than 3"
        args.tuner = True
        assert args.con_tune_ws >= 0 and args.con_tune_NV >= 1, "con_tune_ws or con_tune_NV not valid"

    if args.llm_gen_size == 0:
        args.llm_gen_size = args.pop_size
    elif args.llm_gen_size < 0:
        args.llm_gen_size = int(-1 * args.llm_gen_size * args.pop_size)
    print(f"llm_gen_size = {args.llm_gen_size}")

    if args.llm_prev2pop != 0:
        assert args.llm_prev2pop in [0, 1, -1] or args.pop_size >= args.llm_prev2pop > 1, \
            "llm_prev2pop must be 0, 1, -1 or pop_size>=n>1"
        print(
            f"args.llm_prev2pop= {args.llm_prev2pop}. 0: 不加入; 1: 直接全保送进pop (当llm_prev_init==prev_all时，相当于直接使用上一次的pop; 效果不好); "
            "-1: 全进入候选，等待被选中pop; 其他n>1: 最多保送1/n pop_size")

    print('============================\n', args, '\n============================')
    return args

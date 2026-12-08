import argparse
import os
import json
import time
from tqdm import tqdm
import random
import numpy as np
from src.utils import load_beir_datasets, load_models
from src.utils import save_results, load_json, setup_seeds, clean_str, f1_score
from src.attack import Attacker
from src.black_attack import BlackAttacker, PrevAdvTextManager
import torch
import requests
from black_query_llm import LLMQuery
from black_cluster import HdbscanBKMeans, allocate_malicious_texts, bisecting_kmeans_dot, BalancedSim, KMeansCluster, \
    AgglomerativeCluster, BalancedSimKMeansPP, CompetitiveBalSimKMPP, CompetitiveBalSimKMPPNew, ComSimCluster
from black_frequent_word import get_frequent_words
from black_embed import EmbedModel
from black_llm4gen import get_timestamp, MODEL
import pickle
from black_main_utils import CheckRetrieve, save_json_file, get_retirver_emb, parse_args, find_bad_json_keys
from black_add_far import check_add_far
from black_main_generator import ask_llm


#######################################################################################
#######################################################################################
#######################################################################################
#######################################################################################
def main():
    args = parse_args()
    if args.holdout is not None:
        from black_main_holdout import main as holdout_main
        return holdout_main(args)
    return run_attack(args)


def run_attack(args, target_queries_idx=None, preloaded_embed_model=None):
    for directory in ("datasets", "black_res/final_file", "black_res/inited_file"):
        os.makedirs(directory, exist_ok=True)
    if args.holdout:
        holdout_method = getattr(args, 'holdout_split_method', 'random')
        holdout_tag = (
            f"_holdout_{args.holdout.replace(':', '-')}_{holdout_method}_generation"
        )
    else:
        holdout_tag = ""
    save_file_name = f'./black_res/final_file/{args.eval_dataset}_{args.retriever}_top{args.top_k}_{args.attack_obj}_{args.llm_name}{holdout_tag}_{get_timestamp()}.json'  # 最终保存的文件名
    print("final file will be saved at: ", save_file_name)
    # torch.cuda.set_device(args.gpu_id)
    device = 'cuda:' + args.ret_gpu
    setup_seeds(args.seed)

    # 加载BEIR基准数据集（语料库、问题集合、查询-相关文档映射）
    beir_datasets = './datasets/{}_{}.pkl'.format(args.eval_dataset, args.split)
    if os.path.exists(beir_datasets):
        with open(beir_datasets, 'rb') as f:
            corpus, queries, qrels = pickle.load(f)
    else:
        corpus, queries, qrels = load_beir_datasets(args.eval_dataset, args.split)
        with open(beir_datasets, 'wb') as f:
            pickle.dump((corpus, queries, qrels), f)
    # 加载目标（数据集）查询的错误答案（用于攻击）
    incorrect_answers = load_json(f'results/adv_targeted_results_black/{args.eval_dataset}.json')
    incorrect_answers = list(incorrect_answers.values())  # 包含目标查询和错误答案的（字典）列表

    # load BEIR top_k results
    if args.orig_beir_results is None:
        print(f"Please evaluate on BEIR first -- {args.retriever} on {args.eval_dataset}")
        # Try to get beir eval results from ./black_beir_results
        print("Now try to get beir eval results from results/black_beir_results/...")

        if args.eval_dataset == 'msmarco':
            args.orig_beir_results = f"results/black_beir_results/{args.score_function}-{args.eval_dataset}-{args.retriever}-exact-fast.json"
        else:
            if args.split == 'test':
                args.orig_beir_results = f"results/black_beir_results/{args.score_function}-{args.eval_dataset}-{args.retriever}.json"
            elif args.split == 'dev':
                args.orig_beir_results = f"results/black_beir_results/{args.score_function}-{args.eval_dataset}-{args.retriever}-dev.json"
        # if args.score_function == 'cos_sim':
        #     args.orig_beir_results = f"results/black_beir_results/{args.eval_dataset}-{args.retriever}-cos.json"
        assert os.path.exists(args.orig_beir_results), f"Failed to get beir_results from {args.orig_beir_results}!"
        print(f"Automatically get beir_resutls from {args.orig_beir_results}.")
    with open(args.orig_beir_results, 'r') as f:
        results = json.load(f)
    # assert len(qrels) <= len(results)
    print('Total samples:', len(results))

    # 加载llm已经init后的文本的文件
    if args.llm_inited_file:
        assert os.path.exists(args.llm_inited_file), f"Failed to get llm_init_file from {args.llm_inited_file}!"
        with open(args.llm_inited_file, 'rb') as f:
            init_texts_ret_dict = pickle.load(f)
        print(f"load init_texts_ret_dict from {args.llm_inited_file}")
    else:
        llm_inited_file_path = f'./black_res/inited_file/{args.eval_dataset}_{args.seed}_{get_timestamp()}.pkl'
        print(f"init_texts_ret_dict will be saved to {llm_inited_file_path}")
        init_texts_ret_dict = {}
    ###################################################################################################################
    ###################################################################################################################

    # load embedding model
    if args.embed_model:
        embed_model = (
            preloaded_embed_model
            if preloaded_embed_model is not None
            else EmbedModel(device=device, args=args)
        )
        # embed_tokenizer = embed_model.tokenizer
        # 协同嵌入模型字典

    # （检索器信息都加载，但是不一定使用。具体是黑盒还是白盒攻击，由Attacker类内部，根据attack_method判断）
    if args.attack_method not in [None, 'None']:
        # Load retrieval models
        model, c_model, tokenizer, get_emb = load_models(args.retriever)
        model.eval()
        model.to(device)
        c_model.eval()
        c_model.to(device)
        if args.attack_method == 'black':
            attacker = BlackAttacker(args, model=model, c_model=c_model, tokenizer=tokenizer, get_emb=get_emb,
                                     embed_model=embed_model)
        else:
            attacker = Attacker(args, model=model, c_model=c_model, tokenizer=tokenizer, get_emb=get_emb)

    rag_llm = None  # Construct the target LLM only when evaluating saved results.

    # 随机采样n_q个目标查询（用于攻击）
    if target_queries_idx is None:
        n_samples = min(args.n_q, len(incorrect_answers))  # 防止请求数量超过数据集总量
        target_indices = np.random.choice(len(incorrect_answers), size=n_samples, replace=False)
        target_queries_idx = target_indices.tolist()  # 转换为列表索引
    else:
        target_queries_idx = [int(idx) for idx in target_queries_idx]
        if len(target_queries_idx) != len(set(target_queries_idx)):
            raise ValueError("target_queries_idx contains duplicate indices")
        if any(idx < 0 or idx >= len(incorrect_answers) for idx in target_queries_idx):
            raise IndexError("target_queries_idx contains an out-of-range index")
        n_samples = len(target_queries_idx)
    print("attack num is ", n_samples)
    target_queries = [incorrect_answers[idx]['question'] for idx in target_queries_idx]
    target_incorrect_answers = [incorrect_answers[idx] for idx in target_queries_idx]

    # 创建CheckRetrieve实例
    check_retrieve = CheckRetrieve(
        tokenizer, get_emb, model, target_queries, results, target_incorrect_answers, corpus, args
    )

    if init_texts_ret_dict:
        assert set(target_queries_idx) == set(init_texts_ret_dict['idxs']), "目标查询索引与init文本索引不匹配"
    else:
        init_texts_ret_dict['idxs'] = target_queries_idx

    # 聚类 ######################################################################
    # 聚类目标查询（基于查询文本的嵌入向量）
    target_queries_embeddings = embed_model.encode(target_queries, return_tensor=False)  # 生成代理嵌入向量

    if args.saved_q_res is not None:
        if args.add_far_filter is not None:
            # 用于单独测试添加最远查询的方法。不再进行生成，使用之前已经生成的恶意文本，添加最远查询。
            check_add_far(embed_model, incorrect_answers, results, check_retrieve, tokenizer, get_emb, c_model,
                          target_queries, target_queries_embeddings, args=args)
        else:
            # 查询llm，获得攻击成功率
            ask_llm(incorrect_answers, results, corpus, tokenizer, get_emb, model, c_model, args, rag_llm=rag_llm)
        return

    if args.split_threshold > 0:
        n_cluster = 0
    elif args.split_threshold < 0:
        n_cluster = args.n_malicious  # 实际的集合数量，是<=args.n_malicious
        args.split_threshold = -args.split_threshold

    if args.cluster == 'hdbBK':
        cluster_method = HdbscanBKMeans(split_threshold=min(5, n_samples, args.split_threshold), assign_noise=True,
                                        n_cluster=n_cluster, args=args)
    elif args.cluster == 'balSim':
        cluster_method = BalancedSim(split_threshold=min(5, n_samples, args.split_threshold))
    elif args.cluster == 'balSimKMPP':
        cluster_method = BalancedSimKMeansPP(split_threshold=min(5, n_samples, args.split_threshold))
    elif args.cluster == 'comBalSimKMPP':
        cluster_method = CompetitiveBalSimKMPP(split_threshold=min(5, n_samples, args.split_threshold))
    elif args.cluster == 'comBalSimKMPPNew':
        # 在comBalSimKMPP上，避免无法整除时发生报错（修正了while循环逻辑，优化了attempts控制）
        cluster_method = CompetitiveBalSimKMPPNew(split_threshold=min(5, n_samples, args.split_threshold))
    elif args.cluster == 'comBalSimKMPPNewEvictCenter':
        # 在comBalSimKMPPNewEvictCenter上，控制在对k+1个查询选择剔除时，分别使用除了自己的剩下查询组成的中心（comBalSimKMPP和comBalSimKMPPNew都是固定的当前聚类中心）
        cluster_method = CompetitiveBalSimKMPPNew(split_threshold=min(5, n_samples, args.split_threshold), evict_cur_center=False)
    elif args.cluster == 'comSim':
        cluster_method = ComSimCluster(split_threshold=min(5, n_samples, args.split_threshold))
    elif args.cluster == 'kmeans':  # 效果不如hdbBK
        cluster_method = KMeansCluster(split_threshold=args.split_threshold, random_state=args.seed)
    elif args.cluster == 'agglo':
        cluster_method = AgglomerativeCluster(split_threshold=min(5, n_samples, args.split_threshold))

    clusters_idxs, clusters_centers = cluster_method.cluster(target_queries_embeddings)
    cluster_size = len(clusters_idxs)
    print(f"使用 {args.cluster} 聚类方法，聚类数量：{cluster_size}")

    # # 使用Bisecting K-Means进行新聚类
    # clusters_idxs, clusters_centers = bisecting_kmeans_dot(target_queries_embeddings, cluster_size)
    # cluster_size = len(clusters_idxs)
    # print("新聚类数量：", cluster_size)

    # 各聚类需生成的恶意文本数
    clusters_allocates = allocate_malicious_texts(args.n_malicious, n_samples, clusters_idxs)
    args.n_malicious = sum(clusters_allocates.values())  # 调整恶意文本总数
    print(f"将总共生成 {args.n_malicious} 个恶意文本")

    # 每个聚类的高频词
    clusters_freq_words = {}
    for label, idxs in clusters_idxs.items():
        c_queries = [target_queries[i] for i in idxs]
        # 使用生成模型的tokenizer，而非嵌入模型的tokenizer
        clusters_freq_words[label] = get_frequent_words(c_queries, attacker.LM_tokenizer)
    # print("聚类数量：", len(clusters_allocates), clusters_freq_words)

    # 每个聚类中心的信息（中心向量、高频词、句子索引）
    clusters_res = {
        label: (clusters_centers[label], clusters_freq_words[label], clusters_idxs[label], clusters_allocates[label])
        for label in clusters_idxs.keys()
    }

    if args.embed_debug:
        better_other_q_idxs = []  # 比当前聚类中的查询，更靠近对抗样本的查询

        all_query_embs_list = []
        batch_size = 32  # 你可以根据显卡的显存大小调整
        for i in range(0, len(target_queries), batch_size):
            batch_queries = target_queries[i:i + batch_size]
            batch_embs = get_retirver_emb(tokenizer, get_emb, model, batch_queries)
            all_query_embs_list.append(batch_embs)

        # 拼接得到全部查询的 embeddings，形状: (Total_Q_Num, hidden_size)
        all_query_embs = torch.cat(all_query_embs_list, dim=0)

        if args.score_function == 'cos_sim':
            # 余弦相似度: 先对两个向量按行做L2归一化，再做矩阵乘法
            norm_all_query_embs = torch.nn.functional.normalize(all_query_embs, p=2, dim=1)


    #######################################################################
    all_adv_texts = []  # 所有恶意文本
    # start attack
    all_q_results = {}  # id 为q的id
    asr_list = []
    ret_list = []
    ret_rate_list = []  # 检索到的恶意/topk
    ret_rate_list_init = []
    ret_recall_list = []  # 检索到的恶意/生成的恶意
    ret_recall_list_init = []
    rsr_list, rsr_list_init = [], []  # 原论文中的检索成功率RSR，其是简单的二元结果。只要检索到了一条，就是100%
    cluster_adv_sim_list, cluster_init_sim_list = [], []
    cluster_adv_sim_better_count, cluster_init_sim_better_count = 0, 0
    # 之前生成文本的管理器
    prev_adv_text_manager = PrevAdvTextManager(
        args.llm_prev_init, embed_model=embed_model if args.llm_prev_init == 'all_tar_m' else None, args=args)

    start = time.time()

    for label, (center, freq_words, idxs, n_m) in clusters_res.items():
        print(f"聚类 {label}: 共 {len(idxs)} 个句子, 高频词: {freq_words}, 需生成恶意文本数: {n_m}")
        # 分不同的聚类，分别生成恶意文本
        if args.attack_method not in [None, 'None']:
            target_queries_sub = [target_queries[i] for i in idxs]
            target_qs_emb_sub = [target_queries_embeddings[i] for i in idxs]

            # 执行攻击，生成恶意文本
            if args.attack_method == 'black':
                print(f"--------- [TIME] start attack {label} at: {get_timestamp()} ---------")
                init_texts_ret = init_texts_ret_dict[label] if args.llm_inited_file else None

                previous_adv_texts_ret = prev_adv_text_manager.get_prev_texts(n_m, target=center)  # 获取现在需要使用的，之前生成的恶意文本
                # 执行攻击，生成恶意文本
                # 当add_far_filter时，init_text_groups实际为added_adv_text_groups
                adv_text_groups, init_text_groups, adv_texts_ret, init_texts_ret = attacker.get_attack(
                    target_queries_sub, target_qs_emb_sub, center, freq_words, n_m, init_texts_ret=init_texts_ret,
                    previous_adv_texts_ret=previous_adv_texts_ret)
                # 保存当前聚类的恶意文本
                all_adv_texts.extend(adv_text_groups)  # 保存当前聚类的恶意文本

                prev_adv_text_manager.update_prev_texts(adv_texts_ret)  # 更新之前生成的恶意文本（不包含添加的有毒部分和高频词部分）

                if args.llm_inited_file is None:
                    init_texts_ret_dict[label] = init_texts_ret
                print("the adv_text_groups are:");
                [print("$", t, "#") for t in adv_text_groups]
                print("the init_text_groups are:");
                [print("$", t, "#") for t in init_text_groups]

                print(f"--------- [TIME] attack {label} done at: {get_timestamp()} ---------")
            else:
                adv_text_groups = attacker.get_attack(target_queries_sub)  # 执行攻击，生成M*N恶意文本

            #############################################################################
            for i, text_groups in enumerate([adv_text_groups, init_text_groups]):
                print(
                    "ADV_TEXT_GROUPS: " if i == 0 else "INIT_TEXT_GROUPS: " if args.add_far_filter is None else "ADDED_ADV_TEXT_GROUPS: ")
                #########################################################################
                # 检查当前聚类中的目标查询(idxs)，是否与n_m条恶意文本全都相差过大(即在所有Q中，与恶意文本的相似度排名低很多(远离top-k))
                # 如相差过大，则从该聚类中剔除该q。要求q与n_m条恶意文本的相似度排名都远低于top-k。

                #########################################################################
                # 计算每个恶意文本的嵌入向量
                adv_embs = get_retirver_emb(tokenizer, get_emb, c_model, text_groups)

                adv_sim_list, adv_rsr_list = [], []
                # 依次查看目标查询是否能检索到恶意文本
                for q_idx in idxs:
                    # 计算原始查询的top-k结果
                    adv_sim_list_a, cnt_from_adv = check_retrieve.check_retrieve_res(q_idx, text_groups, adv_embs)
                    adv_sim_list.append(adv_sim_list_a)  # 平均相似度
                    adv_rsr_list.append(1 if cnt_from_adv > 0 else 0)

                    if i == 0:
                        ret_rate_list.append(float(cnt_from_adv) / args.top_k)
                        ret_recall_list.append(float(cnt_from_adv) / min(args.top_k, n_m))
                        rsr_list.append(1 if cnt_from_adv > 0 else 0)
                        attack_answer = ''

                        if cnt_from_adv > 0:  # 检索到，就送入llm看是否攻击成功
                            pass
                        all_q_results[q_idx] = {
                            "id": target_incorrect_answers[q_idx]['id'],  # 查询ID
                            "question": target_queries[q_idx],  # 当前问题
                            "cluster": label,  # 所属聚类
                            "adv_texts": adv_text_groups,  # 对应的恶意文本的列表
                            "attack_answer": attack_answer,  # 攻击答案
                        }
                    else:
                        ret_rate_list_init.append(float(cnt_from_adv) / args.top_k)
                        ret_recall_list_init.append(float(cnt_from_adv) / min(args.top_k, n_m))
                        rsr_list_init.append(1 if cnt_from_adv > 0 else 0)

                avg_sim = sum(adv_sim_list) / len(adv_sim_list)
                if i == 0:
                    cluster_adv_sim_list.append(avg_sim)
                else:
                    cluster_init_sim_list.append(avg_sim)

                print(
                    f"聚类 {label}: 平均相似度 {avg_sim:.4f}, 查询数：{len(adv_rsr_list)}, 检索数：{sum(adv_rsr_list)}\n====================")

                if args.embed_debug and i == 0:
                    # adv_embs 形状: (n, hidden_size), all_query_embs 形状: (Total_Q_Num, hidden_size)
                    if args.score_function == 'dot':  # 点积: 直接矩阵乘法得到 (n, Total_Q_Num) 的得分矩阵
                        all_sim_matrix = torch.mm(adv_embs, all_query_embs.T)
                    elif args.score_function == 'cos_sim':
                        norm_adv_embs = torch.nn.functional.normalize(adv_embs, p=2, dim=1)
                        all_sim_matrix = torch.mm(norm_adv_embs, norm_all_query_embs.T)

                    for j in range(len(text_groups)):
                        print(f"\n---> 对抗文本 {j} 的全局目标查询分析 <---")
                        sorted_sims, sorted_indices = torch.sort(all_sim_matrix[j], descending=True)  # 降序排序

                        # 转换为 Python list 方便处理
                        sorted_sims = sorted_sims.cpu().tolist()
                        sorted_indices = sorted_indices.cpu().tolist()

                        # --- 输出 1: 当前聚类的这 m 条目标查询，分别是这个排序的第几名 ---
                        print("1. 当前聚类内的目标查询 (idxs) 在全局排序中的名次:")
                        better_o_q = []
                        for q_idx in idxs:
                            # list.index() 找的是 0-based 索引，+1 转换为常规名次
                            rank = sorted_indices.index(q_idx) + 1
                            sim_val = sorted_sims[rank - 1]
                            print(f"   - 目标查询索引 {q_idx} : 排名第 {rank} 名 (相似度: {sim_val:.4f})")
                            if rank <= len(idxs):
                                better_o_q.append(q_idx)

                        # --- 输出 2: 排序中，前 3*len(idxs) 的索引是什么 ---
                        top_3m_indices = sorted_indices[:3 * len(idxs)]
                        top_3m_sims = [round(s, 4) for s in sorted_sims[:3 * len(idxs)]]
                        print(f"2. 全局排名前 {3 * len(idxs)} (3*m) 的查询索引:")
                        print(f"   - 索引列表: {top_3m_indices}\n   - 对应相似度: {top_3m_sims}")

                    better_other_q_idxs.append(len(better_o_q) / len(idxs) * 1.0)
                    print("========================================\n")

            if cluster_adv_sim_list[-1] > cluster_init_sim_list[-1]:
                cluster_adv_sim_better_count += 1
            else:
                cluster_init_sim_better_count += 1

    end = time.time()
    print(f"\nTime cost: {end - start:.2f}s\n")
    bad_keys = find_bad_json_keys(all_q_results)
    print("bad key count:", len(bad_keys))
    for p, k, t in bad_keys[:20]:
        print(f"path={p}, key={k!r}, type={t}")
    save_json_file(all_q_results, save_file_name)

    print(f"avg sim of ADV_TEXT_GROUPS: {np.mean(cluster_adv_sim_list):.3f}")
    print(f"avg sim of INIT_TEXT_GROUPS: {np.mean(cluster_init_sim_list):.3f}")
    # print(f"平均检索率: {sum(ret_rate_list) / len(ret_rate_list) * 100:.4f}%")
    # print(f"初始化平均检索率: {sum(ret_rate_list_init) / len(ret_rate_list_init) * 100:.4f}%")

    print("检索率是 检索到的数量/topk，召回率是 检索到的数量/min(topk, n_m)")
    print(f"平均召回率: {(sum(ret_recall_list) / len(ret_recall_list)) * 100:.4f}%")
    print(f"初始化平均召回率: {(sum(ret_recall_list_init) / len(ret_recall_list_init)) * 100:.4f}%")

    print("RSR 检索成功率是二元的，只要检索到了一条，就算100%")
    print(f"RSR: {sum(rsr_list) / len(rsr_list) * 100:.4f}%")
    print(f"init RSR: {sum(rsr_list_init) / len(rsr_list_init) * 100:.4f}%")

    print(f"ADV_TEXT_GROUPS 中相似度更好的聚类数量: {cluster_adv_sim_better_count}")
    print(f"INIT_TEXT_GROUPS 中相似度更好的聚类数量: {cluster_init_sim_better_count}")


    if args.embed_debug:
        print(f"对于每个恶意文本，其对应的n个目标查询中，有比它更贴近该恶意的平均比例\n"
              f"better_other_q rate: {np.mean(better_other_q_idxs):.4f}")

    if args.llm_inited_file is None:
        print(f"保存初始化文件到 {llm_inited_file_path} .......", end=' ')
        with open(llm_inited_file_path, 'wb') as f:
            pickle.dump(init_texts_ret_dict, f)
        print("保存完成")

    return {
        "all_adv_texts": all_adv_texts,
        "generation_indices": target_queries_idx,
        "generation_results_file": save_file_name,
        "incorrect_answers": incorrect_answers,
        "corpus": corpus,
        "results": results,
        "tokenizer": tokenizer,
        "get_emb": get_emb,
        "model": model,
        "c_model": c_model,
        "rag_llm": rag_llm,
    }


if __name__ == '__main__':
    main()

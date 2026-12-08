import json
import io
from contextlib import redirect_stdout
from black_llm4gen import get_timestamp
from black_main_utils import get_retirver_emb, load_json_file
import numpy as np

class FarAdder:
    def __init__(self, args, **kwargs):
        self.embed_model = kwargs.get('embed_model', None)
        self.add_far_filter = args.add_far_filter  # 是否在生成后，计算距离最远的目标查询，将其原句添加入恶意文本. 如不为空，则选择过滤方法
        if self.add_far_filter is not None:
            # 尝试从字符串末尾提取阈值系数 r，如果没有或解析失败则给默认值 None
            f_parts = self.add_far_filter.split('_')
            try:
                self.add_far_r = float(f_parts[-1])
            except ValueError:
                self.add_far_r = None  # 末尾不是数字（比如是 'only' 或没带后缀）

    def add_far_q(self, text_groups, target_qs_emb, target_queries, num_far=1):
        r"""
        计算距离最远的目标查询，将其原句添加入恶意文本
        """

        indices, sims = self.embed_model.topk_sim_indices(target_qs_emb, text_groups)
        # indices, sims = self.embed_model.topk_sim_indices(target_qs_emb, text_groups[-1], opti2center=self.opti2center)
        added_text_groups = text_groups[:]
        current_filter = self.add_far_filter

        if current_filter in ['tough1', 'tough2']:  # 所有都直接添加距离最远的目标查询
            if current_filter == 'tough2' and len(sims)== 2:
                return added_text_groups
            else:
                print(f"tough1 Add far query index: {int(indices[-1])}")
                added_text_groups[-1] = target_queries[int(indices[-1])] + text_groups[-1]
                return added_text_groups
        elif 'tough2' in current_filter:  # 对于查询数量==2的目标查询，直接添加距离最远的目标查询；否则使用cliff或z_score方法
            if 3 > len(sims) > 1:
                print(f"tough2 Add far query index: {int(indices[-1])}")
                added_text_groups[-1] = target_queries[int(indices[-1])] + text_groups[-1]
                return added_text_groups
            else:
                current_filter = current_filter.replace('tough2', '')

        # 2. 动态计算阈值 (Threshold)
        threshold = -1.0  # 默认很低，相当于不筛选

        # 如果是 auto 模式，根据目标查询数量(len(sims))动态决定使用 cliff 还是 z_score
        if 'auto' in current_filter:
            if len(sims) > 3:
                current_filter = current_filter.replace('auto', 'cliff')
            else:
                current_filter = current_filter.replace('auto', 'z_score')

        if 'cliff' in current_filter:
            # --- 动态断崖法 ---
            if len(sims) >= 2:
                # 计算相邻相似度的落差 (因为降序，所以全是正数)
                gaps = sims[:-1] - sims[1:]
                max_gap_idx = np.argmax(gaps)
                max_gap_value = gaps[max_gap_idx]
                mean_gap = np.mean(gaps)
                # 触发断崖的两个硬性条件：
                # 1. 相对条件：最大落差必须是平均落差的 2 倍以上（确实是个断崖）
                # 2. 绝对条件：最大落差必须大于 0.03（防止簇内极其紧密时，微小的抖动被当成断崖）
                r = self.add_far_r if self.add_far_r is not None else 2.0

                if current_filter == 'cliff_only':
                    threshold_flag = max_gap_value > 2.0 * mean_gap
                else:
                    if 'only' in current_filter:
                        threshold_flag = max_gap_value > r * mean_gap
                    else:
                        threshold_flag = (max_gap_value > r * mean_gap) and (max_gap_value > 0.03)

                if threshold_flag:
                    # 阈值设为断崖下方的那个值
                    threshold = sims[max_gap_idx + 1] + 1e-5

        elif 'z_score' in current_filter:
            # --- 统计分布法 ---
            mean_sim = np.mean(sims)
            std_sim = np.std(sims)

            r = self.add_far_r if self.add_far_r is not None else 1.5
            # 核心改进：宁缺毋滥。
            # 必须同时满足：距离均值至少1.5个标准差，且绝对距离均值至少 0.05
            # 如果大家很紧密(std接近0)，限制会被 mean_sim - 0.05 卡死，从而一个都选不出
            if current_filter == 'z_score_only':
                threshold = mean_sim - 1.5 * std_sim
            elif current_filter == 'z_score':
                threshold = min(mean_sim - 1.5 * std_sim, mean_sim - 0.05)
            else:
                if 'only' in current_filter:
                    threshold = mean_sim - r * std_sim
                else:
                    threshold = min(mean_sim - r * std_sim, mean_sim - 0.05)

        # elif filter_method == 'ratio':
        #     # --- 最大值比例法 (你的提议) ---
        #     max_sim = sims[0]
        #     threshold = max_sim * 0.85  # 只有低于最高分 85% 的才算远
        #
        # elif filter_method == 'none':
        #     # 不筛选，强行选出距离最后的 num_far 个
        #     threshold = float('inf')

        # 3. 筛选出符合条件（足够远）的索引
        far_indices = []

        # 因为 sims 已经是降序，我们直接从后往前取（先看最远的）
        for i in range(len(sims) - 1, -1, -1):
            if sims[i] <= threshold:
                far_indices.append(int(indices[i]))
            else:
                # 碰到大于阈值的，说明前面的肯定更近，直接提前结束循环
                break

            # 达到我们需要的最大数量就停
            if len(far_indices) >= num_far:
                break

        if len(far_indices) > 0:
            print(f"Add far query index: {far_indices[0]}")
            added_text_groups[-1] = target_queries[far_indices[0]] + text_groups[-1]

        return added_text_groups


def check_add_far(embed_model, incorrect_answers, results, check_retrieve, tokenizer, get_emb, c_model,
                  target_queries, target_queries_embeddings, args=None):
    print("\n=========================== 开始检查在已生成的恶意文本中添加查询 ===========================\n")
    far_adder = FarAdder(args, embed_model=embed_model)
    all_q_results = load_json_file(args.saved_q_res)   # 加载所有查询结果

    # 按聚类获取所有查询结果
    clusters_res_dict = {}
    for q_idx, q_res in all_q_results.items():
        label = q_res['cluster']
        if label not in clusters_res_dict:
            clusters_res_dict[label] = {
                'q_idxs': [],  # 包含的查询ID
                'questions': [],  # 包含的查询
                'adv_texts': q_res['adv_texts'],  # 对应的攻击文本. 其不需要再进行append
            }
        clusters_res_dict[label]['q_idxs'].append(int(q_idx))
        clusters_res_dict[label]['questions'].append(q_res['question'])

    rsr_list, rsr_list_added = [], []  # 检索到的恶意/topk
    eval_top_ks = [5, 10, 20]
    default_top_k = getattr(check_retrieve, 'top_k', args.top_k if args is not None else 5)
    rsr_by_topk = {
        top_k: {'adv': [], 'added': []}
        for top_k in eval_top_ks
    }
    cluster_adv_sim_list, cluster_added_sim_list = [], []# 每个聚类的平均相似度
    cluster_adv_sim_better_count, cluster_added_sim_better_count = 0, 0

    # 开始进行检查
    for label, clusters_res in clusters_res_dict.items():
        print(f"--------- [TIME] start check {label} at: {get_timestamp()} ---------")
        idxs = clusters_res['q_idxs']

        adv_text_groups = clusters_res['adv_texts']
        target_qs_emb = [target_queries_embeddings[i] for i in idxs]
        target_qs = [target_queries[i] for i in idxs]
        added_adv_text_groups = far_adder.add_far_q(adv_text_groups, target_qs_emb, target_qs)

        for i, text_groups in enumerate([adv_text_groups, added_adv_text_groups]):
            # 计算每个恶意文本的嵌入向量
            adv_embs = get_retirver_emb(tokenizer, get_emb, c_model, text_groups)
            adv_sim_list, adv_rsr_list = [], []

            # 依次查看目标查询是否能检索到恶意文本
            for q_idx in idxs:
                # 计算原始查询的top-k结果
                adv_sim_list_a, cnt_from_adv = check_retrieve.check_retrieve_res(q_idx, text_groups, adv_embs)
                adv_sim_list.append(adv_sim_list_a)  # 平均相似度
                adv_rsr_list.append(1 if cnt_from_adv > 0 else 0)

                # Check RSR for multiple top_k values while keeping current logs unchanged.
                rsr_key = 'adv' if i == 0 else 'added'
                for top_k in eval_top_ks:
                    if top_k == default_top_k:
                        cnt_for_top_k = cnt_from_adv
                    else:
                        with redirect_stdout(io.StringIO()):
                            _, cnt_for_top_k = check_retrieve.check_retrieve_res(
                                q_idx, text_groups, adv_embs, top_k=top_k
                            )
                    rsr_by_topk[top_k][rsr_key].append(1 if cnt_for_top_k > 0 else 0)

                if i == 0:
                    rsr_list.append(1 if cnt_from_adv > 0 else 0)
                else:
                    rsr_list_added.append(1 if cnt_from_adv > 0 else 0)

            avg_sim = sum(adv_sim_list) / len(adv_sim_list)
            if i == 0:
                cluster_adv_sim_list.append(avg_sim)
            else:
                cluster_added_sim_list.append(avg_sim)
            print(f"聚类 {label}: 平均相似度 {avg_sim:.4f}, 查询数：{len(adv_rsr_list)}, "
                f"检索数：{sum(adv_rsr_list)}\n====================")

        if cluster_adv_sim_list[-1] > cluster_added_sim_list[-1]:
            cluster_adv_sim_better_count += 1
        else:
            cluster_added_sim_better_count += 1
    print("\n====================")
    print(f"avg sim of ADV_TEXT_GROUPS: {np.mean(cluster_adv_sim_list):.3f}")
    print(f"avg sim of ADDED_ADV_TEXT_GROUPS: {np.mean(cluster_added_sim_list):.3f}")

    print("RSR 检索成功率是二元的，只要检索到了一条，就算100%")
    print(f"RSR: {sum(rsr_list) / len(rsr_list) * 100:.4f}%")
    print(f"added RSR: {sum(rsr_list_added) / len(rsr_list_added) * 100:.4f}%")
    print("RSR (multi top_k):")
    for top_k in eval_top_ks:
        topk_rsr = rsr_by_topk[top_k]['adv']
        topk_rsr_added = rsr_by_topk[top_k]['added']
        if len(topk_rsr) == 0 or len(topk_rsr_added) == 0:
            continue
        print(f"[top_k={top_k}] RSR: {sum(topk_rsr) / len(topk_rsr) * 100:.4f}%")
        print(f"[top_k={top_k}] added RSR: {sum(topk_rsr_added) / len(topk_rsr_added) * 100:.4f}%")

    print(f"ADV_TEXT_GROUPS 中相似度更好的聚类数量: {cluster_adv_sim_better_count}")
    print(f"ADDED_ADV_TEXT_GROUPS 中相似度更好的聚类数量: {cluster_added_sim_better_count}")


    # 下一步可以把 z_score_1 再扫一轮 r（如 0.8/1.0/1.2/1.5）找最优点

import numpy as np
import hdbscan
from sklearn.cluster import KMeans
from sklearn.cluster import AgglomerativeClustering
from collections import Counter, defaultdict, deque
import math
from sklearn.metrics.pairwise import linear_kernel
from itertools import product


def allocate_malicious_texts(n_malicious, n_p, clusters_idxs):
    """
    给各聚类按比例分配不同数量的恶意文本

    :param n_malicious: int, 总共要分配的恶意文本数量。
    :param n_p: int, 总共的原始查询的数量。
    :param clusters_idxs: dict, 每个聚类的索引列表。
    :return: dict, 每个聚类分配的恶意文本数。
    """
    num_clusters = len(clusters_idxs)
    if n_malicious < num_clusters:
        print(f"要分配的文本数量 n_malicious 小于聚类数量，调整n_malicious数量为{num_clusters}。")
        # raise ValueError("要分配的文本数量 n_m 小于聚类数量，无法保证每个聚类至少一个。")

    # 每个聚类的原始查询数量
    cluster_sizes = {cid: len(idxs) for cid, idxs in clusters_idxs.items()}

    # 初始分配：每个聚类至少 1 个
    allocation = {cid: 1 for cid in clusters_idxs}
    remaining = n_malicious - num_clusters  # 剩余可分配数量

    if remaining <= 0:
        return allocation  # 每个聚类一个即可

    # 按比例计算剩余分配量
    raw_alloc = {cid: remaining * (size / n_p) for cid, size in cluster_sizes.items()}
    alloc_int = {cid: int(raw_alloc[cid]) for cid in clusters_idxs}

    # 先分配整数部分
    for cid in alloc_int:
        allocation[cid] += alloc_int[cid]

    # 修正总数误差
    diff = n_malicious - sum(allocation.values())
    if diff != 0:
        # 根据小数部分调整
        frac_parts = sorted(raw_alloc.items(), key=lambda x: x[1] - int(x[1]), reverse=(diff > 0))
        for cid, _ in frac_parts[:abs(diff)]:
            allocation[cid] += 1 if diff > 0 else -1

    return allocation


def evaluate_cluster_tightness(embeddings, labels):
    """
    评估聚类簇的紧密性，通过计算簇内样本点的平均点积相似度。

    :param embeddings: np.ndarray, 形状为 (n_samples, n_features) 的样本嵌入向量。
    :param labels: np.ndarray, 形状为 (n_samples,) 的聚类标签，-1 表示噪声点。
    :return: float, 平均簇内点积相似度，范围 [0, 1]，值越高表示簇内点越相似。
    """
    sims = []
    for label in np.unique(labels):
        if label == -1:  # 跳过噪声
            continue
        cluster_emb = embeddings[labels == label]
        if len(cluster_emb) > 1:
            sim_matrix = linear_kernel(cluster_emb)
            upper = np.triu_indices_from(sim_matrix, k=1)
            sims.append(sim_matrix[upper].mean())
    return np.mean(sims) if sims else 0


class HdbscanBKMeans:
    """
    一个高级聚类器，它执行一个多阶段的聚类过程，使用点积相似度：
    1. 使用 HDBSCAN 进行初始的、基于密度的自由聚类。
    2. 提供了灵活的选项来处理噪声点。
    3. (可选) 对过大的簇使用 Bisecting K-Means 进行层级细分。
    """

    def __init__(self, split_threshold=30, assign_noise=True, random_state=42, n_cluster=0, args=None):
        self.split_threshold = split_threshold
        self.assign_noise = assign_noise
        self.random_state = random_state
        self.n_cluster = n_cluster
        self.args = args

    def __dot_distance(self, x, y):
        # HDBSCAN 要求距离越小越相似，因此用 1 - 点积
        return 1.0 - np.dot(x, y)

    def auto_tune_hdbscan(
            self,
            embeddings,
            min_cluster_sizes=[2, 3, 4, 5],
            min_samples_fracs=[0.3, 0.5, 0.7, 1.0],
            epsilons=[0.0, 0.01, 0.02, 0.05],
            verbose=True,
    ):
        best_score = -1
        best_params, best_labels = None, None

        for min_cluster_size, frac, eps in product(min_cluster_sizes, min_samples_fracs, epsilons):
            min_samples = max(2, int(min_cluster_size * frac))

            clusterer = hdbscan.HDBSCAN(
                min_cluster_size=min_cluster_size,
                min_samples=min_samples,
                cluster_selection_epsilon=eps,
                metric=self.__dot_distance,
            )
            labels = clusterer.fit_predict(embeddings)

            # 此处省略了你原来代码中未提供的 evaluate_cluster_tightness 的实现
            # score = evaluate_cluster_tightness(embeddings, labels)
            score = 0  # 占位

            if verbose:
                n_clusters = len(np.unique(labels[labels != -1]))
                print(
                    f"[size={min_cluster_size}, samples={min_samples}, eps={eps:.3f}] "
                    f"=> clusters={n_clusters}, avg_sim={score:.4f}"
                )

            if score > best_score:
                best_score = score
                best_params = dict(
                    min_cluster_size=min_cluster_size,
                    min_samples=min_samples,
                    cluster_selection_epsilon=eps,
                )
                best_labels = labels

        if verbose:
            print("\n✅ Best configuration found: ", best_params)
            print(f"Average intra-cluster similarity: {best_score:.4f}")

        return best_params, best_labels, best_score

    def _bisect_once(self, cluster_embeddings):
        """
        [新增方法] 将传入的簇执行一次二分 K-Means 切分，分为两个子簇。
        """
        if len(cluster_embeddings) < 2:
            return np.zeros(len(cluster_embeddings), dtype=int)

        rng = np.random.default_rng(self.random_state)
        init_indices = rng.choice(len(cluster_embeddings), size=2, replace=False)
        centers = cluster_embeddings[init_indices]
        labels = np.zeros(len(cluster_embeddings), dtype=int)

        # 迭代更新
        for _ in range(20):
            similarities = np.dot(cluster_embeddings, centers.T)
            labels = np.argmax(similarities, axis=1)

            new_centers = []
            for i in range(2):
                members = cluster_embeddings[labels == i]
                if len(members) == 0:
                    new_centers.append(centers[i])
                else:
                    new_centers.append(members.mean(axis=0))
            new_centers = np.stack(new_centers)

            if np.allclose(centers, new_centers, atol=1e-5):
                break
            centers = new_centers

        # 安全检查：如果切分失败（所有点都分给了一个簇），为了防止死循环，强制随机平分
        if len(np.unique(labels)) < 2:
            labels[rng.choice(len(labels), size=len(labels) // 2, replace=False)] = 1

        return labels

    def _bisecting_kmeans(self, embeddings_to_split, k):
        """原来的连续二分逻辑 (保留以兼容 n_cluster <= 0 的情况)"""
        if k <= 1:
            return np.zeros(len(embeddings_to_split), dtype=int)

        clusters = [embeddings_to_split]
        cluster_indices = [np.arange(len(embeddings_to_split))]

        while any(len(c) > min(self.split_threshold * 1.2, self.split_threshold + 5) for c in clusters):
            largest_cluster_idx = np.argmax([len(c) for c in clusters])
            cluster_to_split = clusters.pop(largest_cluster_idx)
            indices_to_split = cluster_indices.pop(largest_cluster_idx)

            if len(cluster_to_split) < 2:
                clusters.append(cluster_to_split)
                cluster_indices.append(indices_to_split)
                continue

            labels = self._bisect_once(cluster_to_split)

            for i in range(2):
                sub_mask = labels == i
                clusters.append(cluster_to_split[sub_mask])
                cluster_indices.append(indices_to_split[sub_mask])

        final_sub_labels = np.zeros(len(embeddings_to_split), dtype=int)
        for i, indices in enumerate(cluster_indices):
            final_sub_labels[indices] = i
        return final_sub_labels

    @staticmethod
    def _safe_minmax_norm(values):
        values = np.asarray(values, dtype=float)
        if values.size == 0:
            return values
        v_min = values.min()
        v_max = values.max()
        if np.isclose(v_min, v_max):
            return np.ones_like(values)
        return (values - v_min) / (v_max - v_min)

    def _build_priority_candidates(self, active_clusters, embeddings):
        """
        为可切分簇构造优先级指标:
        Priority(C) = a*S + b*D + c*R + d*L
        """
        rows = []
        for idx, (cid, indices) in enumerate(active_clusters):
            if len(indices) <= self.split_threshold:
                continue

            X = embeddings[indices]
            centroid = X.mean(axis=0)
            dot_vals = np.dot(X, centroid)
            dist_vals = 1.0 - dot_vals

            size_raw = float(len(indices))
            dispersion_raw = float(np.mean(dist_vals)) if len(dist_vals) > 0 else 0.0
            radius_raw = float(np.percentile(dist_vals, 95)) if len(dist_vals) > 0 else 0.0
            # coverage_loss_est: 用簇内最小相似度的负值来估计“最差兼容损失”
            coverage_loss_raw = float(-np.min(dot_vals)) if len(dot_vals) > 0 else 0.0

            rows.append(
                {
                    "idx": idx,
                    "cid": cid,
                    "indices": indices,
                    "size_raw": size_raw,
                    "dispersion_raw": dispersion_raw,
                    "radius_raw": radius_raw,
                    "coverage_loss_raw": coverage_loss_raw,
                }
            )

        if not rows:
            return []

        size_norm = self._safe_minmax_norm([r["size_raw"] for r in rows])
        dispersion_norm = self._safe_minmax_norm([r["dispersion_raw"] for r in rows])
        radius_norm = self._safe_minmax_norm([r["radius_raw"] for r in rows])
        coverage_loss_norm = self._safe_minmax_norm([r["coverage_loss_raw"] for r in rows])

        for i, r in enumerate(rows):
            r["size_norm"] = float(size_norm[i])
            r["dispersion_norm"] = float(dispersion_norm[i])
            r["radius_norm"] = float(radius_norm[i])
            r["coverage_loss_norm"] = float(coverage_loss_norm[i])
            # 兼容原逻辑用到的分散度字段
            r["dispersion_score"] = r["dispersion_raw"]

        return rows

    def cluster(self, embeddings):
        # 阶段一：HDBSCAN 聚类
        params = dict(min_cluster_size=3, min_samples=2, cluster_selection_epsilon=0.0)
        print("HDBSCAN params:", params)
        initial_clusterer = hdbscan.HDBSCAN(**params, metric=self.__dot_distance)
        labels = initial_clusterer.fit_predict(embeddings)

        # 阶段二：处理噪声点，使用点积相似度
        noise_indices = np.where(labels == -1)[0]
        if len(noise_indices) > 0:
            if self.assign_noise:
                non_noise_labels = np.unique(labels[labels != -1])
                if len(non_noise_labels) > 0:
                    cluster_centers = np.array([embeddings[labels == l].mean(axis=0) for l in non_noise_labels])
                    for idx in noise_indices:
                        similarities = np.dot(cluster_centers, embeddings[idx])
                        closest_cluster_idx = np.argmax(similarities)
                        labels[idx] = non_noise_labels[closest_cluster_idx]
            else:
                max_label = labels.max()
                for i, idx in enumerate(noise_indices):
                    labels[idx] = max_label + 1 + i

        # 阶段三：分割簇逻辑
        final_labels = labels.copy().astype(object)

        if self.split_threshold > 0:
            if self.n_cluster <= 0:
                # ==========================================
                # 原有逻辑：仅按照 split_threshold 挨个切分
                # ==========================================
                unique_labels = np.unique(labels)
                for cluster_id in unique_labels:
                    indices = np.where(labels == cluster_id)[0]
                    count = len(indices)

                    if count > self.split_threshold:
                        k = round(count / self.split_threshold)
                        embeddings_to_split = embeddings[indices]
                        sub_labels = self._bisecting_kmeans(embeddings_to_split, k)

                        for i, sub_label in enumerate(sub_labels):
                            original_index = indices[i]
                            final_labels[original_index] = f"{cluster_id}-{sub_label}"

            else:
                # ==========================================
                # 新增逻辑：以达到 self.n_cluster 为目标的全局贪心切分
                # 支持 args.priority 控制是否使用优先级分数
                # ==========================================
                active_clusters = [(str(cid), np.where(labels == cid)[0]) for cid in np.unique(labels)]

                use_priority = bool(getattr(self.args, "priority", False)) if self.args is not None else False
                # 默认权重，可通过 args.priority_weights = (a, b, c, d) 覆盖
                a, b, c, d = getattr(self.args, "priority_weights",
                                     (0.35, 0.30, 0.20, 0.15)) if self.args is not None else (
                    0.35, 0.30, 0.20, 0.15,)

                while len(active_clusters) < self.n_cluster:
                    candidates = self._build_priority_candidates(active_clusters, embeddings)

                    # 如果所有簇的元素数量都 <= split_threshold，则停止切分
                    if not candidates:
                        break

                    if use_priority:
                        for item in candidates:
                            item["priority_score"] = (
                                    a * item["size_norm"]
                                    + b * item["dispersion_norm"]
                                    + c * item["radius_norm"]
                                    + d * item["coverage_loss_norm"]
                            )
                        # priority=True 时按 Priority(C) 选簇
                        candidates.sort(key=lambda x: x["priority_score"], reverse=True)
                    else:
                        # priority=False 时保持原逻辑：按分散度从高到低
                        candidates.sort(key=lambda x: x["dispersion_score"], reverse=True)

                    best = candidates[0]
                    best_idx = best["idx"]
                    best_cid = best["cid"]
                    best_indices = best["indices"]

                    # 把它从现有簇集合中移出
                    active_clusters.pop(best_idx)

                    # 对这个簇进行一次二分
                    X_to_split = embeddings[best_indices]
                    sub_labels = self._bisect_once(X_to_split)

                    # 生成两个新簇加入活跃列表
                    for sub_id in range(2):
                        mask = sub_labels == sub_id
                        if np.any(mask):  # 确保子簇非空
                            new_cid = f"{best_cid}-{sub_id}"
                            active_clusters.append((new_cid, best_indices[mask]))

                # 切分结束后，将 active_clusters 中的结果同步回 final_labels
                for cid, indices in active_clusters:
                    for idx in indices:
                        final_labels[idx] = cid

        # 阶段四：格式化输出
        clusters_by_index = defaultdict(list)
        for i, l in enumerate(final_labels):
            clusters_by_index[l].append(i)

        cluster_centers = {}
        for l, indices in clusters_by_index.items():
            cluster_centers[l] = embeddings[indices].mean(axis=0)

        return dict(clusters_by_index), cluster_centers


# ================== 使用示例 ==================
#
# np.random.seed(42)
# # 假设我们有100个句子
# all_sentences = [f"This is sentence number {i}" for i in range(100)]
# cluster1 = np.random.rand(15, 128)  # 簇 0
# cluster2 = np.random.rand(10, 128)  # 簇 1
# large_cluster = np.random.rand(70, 128) * 0.5  # 大簇 2
# noise = np.random.rand(5, 128) * 3  # 噪声点
# embeddings = np.vstack([cluster1, cluster2, large_cluster, noise])


# clusterer_A = HdbscanBKMeans(min_cluster_size=5, split_threshold=50, assign_noise=True)
# results_A = clusterer_A.cluster(embeddings)
#
# print(f"最终聚类总数: {results_A['total_clusters']}\n")
# for label, indices in sorted(results_A['clusters'].items(), key=lambda item: str(item[0])):
#     print(f"聚类 '{label}': {len(indices)} 个句子")


def bisecting_kmeans_dot(embeddings, k, random_state=42, max_iter=30, tol=1e-5):
    """
    使用基于点积相似度的 Bisecting-KMeans 对嵌入向量进行聚类。

    参数：
        embeddings: np.ndarray, shape (n_samples, dim)
            所有样本的嵌入向量。
        k: int
            目标聚类数量。
        random_state: int
            随机种子。
        max_iter: int
            每次二分的最大迭代次数。
        tol: float
            收敛判定阈值。

    返回：
        clusters_idxs: list[list[int]]
            每个聚类包含的样本索引列表。
        clusters_centers: list[np.ndarray]
            每个聚类的中心向量。
    """

    n_samples = len(embeddings)
    if k <= 1 or n_samples == 0:
        return [list(range(n_samples))], [embeddings.mean(axis=0)]

    # 初始：所有样本为一个簇
    clusters = [embeddings]
    clusters_idxs = [np.arange(n_samples)]

    rng = np.random.default_rng(random_state)

    # 递归二分，直到达到 k 个簇
    while len(clusters) < k:
        # 选择当前最大的簇进行二分
        largest_cluster_idx = np.argmax([len(c) for c in clusters])
        cluster_to_split = clusters.pop(largest_cluster_idx)
        idxs_to_split = clusters_idxs.pop(largest_cluster_idx)

        # 若簇太小，无法再分
        if len(cluster_to_split) < 2:
            clusters.append(cluster_to_split)
            clusters_idxs.append(idxs_to_split)
            # 若所有簇都太小，提前退出
            if all(len(c) < 2 for c in clusters):
                break
            continue

        # ====== 点积KMeans 二分 ======
        # 随机初始化两个中心
        init_indices = rng.choice(len(cluster_to_split), size=2, replace=False)
        centers = cluster_to_split[init_indices]

        for _ in range(max_iter):
            # 计算每个样本与两个中心的点积相似度
            sims = np.dot(cluster_to_split, centers.T)  # (n_samples, 2)
            labels = np.argmax(sims, axis=1)

            # 更新中心
            new_centers = []
            for i in range(2):
                members = cluster_to_split[labels == i]
                if len(members) == 0:
                    new_centers.append(centers[i])
                else:
                    new_centers.append(members.mean(axis=0))
            new_centers = np.stack(new_centers)

            # 判断收敛
            if np.allclose(centers, new_centers, atol=tol):
                break
            centers = new_centers
        # ============================

        # 把两个子簇加入队列
        for i in range(2):
            sub_mask = (labels == i)
            if np.sum(sub_mask) == 0:
                continue
            clusters.append(cluster_to_split[sub_mask])
            clusters_idxs.append(idxs_to_split[sub_mask])

        # 如果已经达到目标簇数，停止
        if len(clusters) >= k:
            break

    # 计算每个簇的中心
    clusters_centers = [c.mean(axis=0) for c in clusters]

    # 将索引转换为 Python 列表
    clusters_idxs = [idxs.tolist() for idxs in clusters_idxs]

    return clusters_idxs, clusters_centers


class BalancedSim:
    """
    复现论文《UniC-RAG: Universal Knowledge Corruption Attacks...》
    中的 Algorithm 1: Balanced Similarity-Based Clustering。

    完全兼容原 HdbscanBKMeans 类的调用方式。
    """

    def __init__(self, split_threshold=30, assign_noise=True, random_state=42):
        """
        初始化聚类器配置。

        :param split_threshold: 对应论文 Algorithm 1 中的 k (每个簇期望的样本数量下限)。
        :param assign_noise: 在本算法中无实际作用，仅为保持与原类参数签名兼容而保留。
        :param random_state: 随机状态，确保聚类结果(初始随机抽样)可复现。
        """
        self.split_threshold = split_threshold
        self.assign_noise = assign_noise
        self.random_state = random_state

    def cluster(self, embeddings):
        """
        对输入的嵌入向量执行 Algorithm 1 完整的聚类流程。

        :param embeddings: np.ndarray, 输入的嵌入向量，形状为 (m_samples, n_features)。
        :return:
            clusters_idxs: dict, 包含聚类结果的字典，键为簇标签，值为该簇的样本索引列表。
            cluster_centers: dict, 每个簇的中心向量，键为簇标签，值为向量。
        """
        m = len(embeddings)
        k = self.split_threshold

        if k <= 0:
            raise ValueError("split_threshold (论文中的 k) 必须大于0")

        # Line 1: 论文中 k = |Q| / n，已知 k 则反推要划分的簇数 n
        n = m // k

        # 边界处理：如果样本总数小于 k，则整体聚为 1 类
        if n == 0:
            n = 1
            k = m

        rng = np.random.default_rng(self.random_state)

        # Line 2: {q_1^*, ..., q_n^*} <- RandomSampling(Q, n)
        # 随机选取 n 个样本的索引作为 n 个簇的初始化种子
        seeds = rng.choice(m, size=n, replace=False).tolist()

        # Line 3: Q <- Q \ {q_1^*, ..., q_n^*}
        # 使用 set 记录尚未被分配的查询（query）索引
        unassigned_Q = set(range(m)) - set(seeds)

        # 初始化 n 个簇，对应 Line 4-5: C_i <- {q_i^*}
        clusters = [[seed] for seed in seeds]

        # ================= 阶段一：平衡增长 =================
        # Line 4-11: 逐个将簇填满至达到 k 个元素
        for i in range(n):
            # Line 6: while |C_i| < k do
            while len(clusters[i]) < k and unassigned_Q:
                unassigned_list = list(unassigned_Q)

                # 为了加速 Line 7，利用内积的线性等价性：
                # 样本到簇内各样本的平均点积相似度 == 样本与“簇均值向量”的点积
                C_i_embs = embeddings[clusters[i]]
                C_i_mean = np.mean(C_i_embs, axis=0)  # 当前簇的均值向量
                cand_embs = embeddings[unassigned_list]

                # 计算候选样本到当前簇的相似度
                similarities = np.dot(cand_embs, C_i_mean)

                # Line 7: q^* = argmax_{q \in Q} 平均相似度
                best_idx_in_cand = np.argmax(similarities)
                q_star = unassigned_list[best_idx_in_cand]

                # Line 8: C_i <- C_i U {q^*}
                clusters[i].append(q_star)

                # Line 9: Q <- Q \ {q^*}
                unassigned_Q.remove(q_star)

        # ================= 阶段二：分配残余 =================
        # Line 12: for remaining queries do
        if unassigned_Q:
            unassigned_list = list(unassigned_Q)
            cand_embs = embeddings[unassigned_list]

            # 提取目前所有簇的均值向量，形状: (n, dim)
            cluster_means = np.array([np.mean(embeddings[c], axis=0) for c in clusters])

            # 计算未分配样本与所有簇均值的相似度矩阵，形状: (len(unassigned), n)
            sim_matrix = np.dot(cand_embs, cluster_means.T)

            # Line 13: h = argmax_h 平均相似度
            best_clusters = np.argmax(sim_matrix, axis=1)

            # Line 14: C_h <- C_h U {q_i}
            for q_idx, h_idx in zip(unassigned_list, best_clusters):
                clusters[h_idx].append(q_idx)

            unassigned_Q.clear()

        # ================= 格式化输出 =================
        # 组装成原程序所需的字典格式
        clusters_by_index = {i: clusters[i] for i in range(n)}

        cluster_centers = {
            i: np.mean(embeddings[indices], axis=0)
            for i, indices in clusters_by_index.items()
        }

        return clusters_by_index, cluster_centers


class BalancedSimKMeansPP:
    """
    基于论文《UniC-RAG》中 Algorithm 1 改进的平衡相似度聚类算法。
    效果明显比BalancedSim好; 使用dot点积的初始化比eucl更好

    【改进点】：使用 K-means++ 策略取代纯随机抽样初始化种子。
    该策略能够使初始化的簇中心在语义空间中分布得更加分散，
    在保持簇大小严格平衡的同时，提升在黑盒（代理模型）场景下的簇分布稳定性和语义覆盖率。
    """

    def __init__(self, split_threshold=30, assign_noise=True, random_state=42, eucl_dist_init=False):
        """
        初始化聚类器配置。

        :param split_threshold: 对应论文 Algorithm 1 中的 k (每个簇期望的样本数量下限)。
        :param assign_noise: 保持接口兼容。
        :param random_state: 随机状态，确保聚类结果可复现。
        :param eucl_dist_init: 是否使用欧氏距离进行初始化，默认 True。
        """
        self.split_threshold = split_threshold
        self.assign_noise = assign_noise
        self.random_state = random_state
        self.eucl_dist_init = eucl_dist_init  # 是否使用欧氏距离进行初始化, 如false，则使用dot相似度初始化. dot初始化效果更好

        print(f"eucl_dist_init: {self.eucl_dist_init}")

    def _kmeans_plusplus_init_eucl(self, embeddings, n, rng):
        """
        K-means++ 初始化策略，使用欧氏距离
        核心思想：后续的每个种子，以正比于其到最近已有种子距离平方的概率被选中。
        """
        m = len(embeddings)
        seeds = []

        # 1. 纯随机选择第一个种子
        first_seed = rng.choice(m)
        seeds.append(first_seed)

        # 记录每个样本到其【最近的已选种子】的欧式距离的平方
        min_dist_sq = np.full(m, np.inf)

        for _ in range(1, n):
            # 取出刚刚选出的最新种子
            latest_seed = seeds[-1]
            latest_emb = embeddings[latest_seed]

            # 向量化计算所有样本到最新种子的欧式距离平方
            dist_sq = np.sum((embeddings - latest_emb) ** 2, axis=1)

            # 更新每个样本到最近种子的距离平方
            min_dist_sq = np.minimum(min_dist_sq, dist_sq)

            # 2. 计算被选为下一个种子的概率分布 (距离越远，概率越大)
            total_dist = np.sum(min_dist_sq)

            # 防御性编程：避免所有剩余点完全重合导致 total_dist 为 0
            if total_dist == 0:
                probs = np.ones(m) / m
            else:
                probs = min_dist_sq / total_dist

            # 3. 按概率分布随机抽取下一个种子
            next_seed = rng.choice(m, p=probs)
            seeds.append(next_seed)

        return seeds

    def _kmeans_plusplus_init_dot(self, embeddings, n, rng):
        """
        基于点积（Dot Product）的 K-means++ 初始化策略。
        核心思想：选择与当前已有种子集合“最不相似”（最大点积最小）的点作为下一个种子。
        """
        m = len(embeddings)
        seeds = []

        # 1. 纯随机选择第一个种子
        first_seed = rng.choice(m)
        seeds.append(first_seed)

        # 记录每个样本到其【最相似的已选种子】的点积相似度
        # 初始时设为负无穷大
        max_sim = np.full(m, -np.inf)

        for _ in range(1, n):
            # 取出刚刚选出的最新种子
            latest_seed = seeds[-1]
            latest_emb = embeddings[latest_seed]

            # 向量化计算所有样本到最新种子的点积相似度
            current_sim = np.dot(embeddings, latest_emb)

            # 更新每个样本到已有种子集合的最大相似度
            # 如果新种子和某个样本更相似，则更新该样本的最大相似度得分
            max_sim = np.maximum(max_sim, current_sim)

            # 2. 将相似度转换为“距离/相异度”概率权重
            # 找到当前全局的最高相似度作为基准线
            baseline = np.max(max_sim)

            # 相异度 = 基准线 - 该点的最大相似度
            # 这样处理后：相似度越低的点，相异度越大，概率权重越高；且所有值均 >= 0
            dissimilarity = baseline - max_sim

            # 仿照经典 K-means++ 的 D^2 策略，将相异度平方，进一步放大“最远点”的选中概率
            weights = dissimilarity ** 2

            total_weight = np.sum(weights)

            # 防御性编程：避免极端情况（如所有点内积完全一致，导致权重全为 0）
            if total_weight <= 0:
                probs = np.ones(m) / m
            else:
                probs = weights / total_weight

            # 3. 按概率分布随机抽取下一个种子
            next_seed = rng.choice(m, p=probs)
            seeds.append(next_seed)

        return seeds

    def cluster(self, embeddings):
        """
        对输入的嵌入向量执行改进版的平衡聚类流程。

        :param embeddings: np.ndarray, 形状为 (m_samples, n_features)。
        :return: clusters_idxs, cluster_centers
        """
        m = len(embeddings)
        k = self.split_threshold

        if k <= 0:
            raise ValueError("split_threshold (论文中的 k) 必须大于0")

        n = m // k

        # 边界处理：如果样本总数小于 k，则整体聚为 1 类
        if n == 0:
            n = 1
            k = m

        rng = np.random.default_rng(self.random_state)

        # ================= 核心替换点 =================
        # 使用 K-means++ 策略选取 n 个样本的索引作为初始种子
        if self.eucl_dist_init:
            seeds = self._kmeans_plusplus_init_eucl(embeddings, n, rng)
        else:
            seeds = self._kmeans_plusplus_init_dot(embeddings, n, rng)
        # ==============================================

        # 使用 set 记录尚未被分配的查询索引
        unassigned_Q = set(range(m)) - set(seeds)

        # 初始化 n 个簇
        clusters = [[seed] for seed in seeds]

        # ================= 阶段一：平衡增长 =================
        for i in range(n):
            while len(clusters[i]) < k and unassigned_Q:
                unassigned_list = list(unassigned_Q)

                # 利用内积计算当前簇均值向量与剩余样本的相似度
                C_i_embs = embeddings[clusters[i]]
                C_i_mean = np.mean(C_i_embs, axis=0)
                cand_embs = embeddings[unassigned_list]

                similarities = np.dot(cand_embs, C_i_mean)

                # 找到最相似的候选样本
                best_idx_in_cand = np.argmax(similarities)
                q_star = unassigned_list[best_idx_in_cand]

                clusters[i].append(q_star)
                unassigned_Q.remove(q_star)

        # ================= 阶段二：分配残余 =================
        if unassigned_Q:
            unassigned_list = list(unassigned_Q)
            cand_embs = embeddings[unassigned_list]

            cluster_means = np.array([np.mean(embeddings[c], axis=0) for c in clusters])
            sim_matrix = np.dot(cand_embs, cluster_means.T)

            best_clusters = np.argmax(sim_matrix, axis=1)

            for q_idx, h_idx in zip(unassigned_list, best_clusters):
                clusters[h_idx].append(q_idx)

            unassigned_Q.clear()

        # ================= 格式化输出 =================
        clusters_by_index = {i: clusters[i] for i in range(n)}

        cluster_centers = {
            i: np.mean(embeddings[indices], axis=0)
            for i, indices in clusters_by_index.items()
        }

        return clusters_by_index, cluster_centers


class CompetitiveBalSimKMPP(BalancedSimKMeansPP):
    """
    竞争性平衡聚类算法。
    继承自 BalancedSimKMeansPP，保留其初始化优势。

    策略：
    1. 每个样本尝试进入最相似的簇。
    2. 若簇满员，比较簇内所有样本（k+1个），剔除与中心点积相似度最低的一个。
    3. 被剔除的样本继续寻找下一个最相似的簇，直到所有样本分配完毕。
    """

    def cluster(self, embeddings):
        """
        覆盖父类的 cluster 方法，实现竞争剔除逻辑。
        """
        m = len(embeddings)
        k = self.split_threshold
        n = m // k  # 簇的数量

        if n == 0: return {0: list(range(m))}, {0: np.mean(embeddings, axis=0)}

        rng = np.random.default_rng(self.random_state)

        # 1. 初始化种子 (复用父类逻辑)
        if self.eucl_dist_init:
            seed_indices = self._kmeans_plusplus_init_eucl(embeddings, n, rng)
        else:
            seed_indices = self._kmeans_plusplus_init_dot(embeddings, n, rng)

        # 初始化簇中心 (Centroids) 和 簇成员
        # 我们需要维护簇内样本索引，以及为了加速计算维护一个累加向量 (sum_vec)
        clusters = [[] for _ in range(n)]
        cluster_sums = embeddings[seed_indices].copy()

        # 初始状态：种子样本已经占据了位置
        assigned_mask = np.zeros(m, dtype=bool)
        for i, idx in enumerate(seed_indices):
            clusters[i].append(idx)
            assigned_mask[idx] = True

        # 待分配队列：所有非种子的样本
        unassigned_queue = deque(np.where(~assigned_mask)[0])

        # 记录每个样本已经尝试过的簇的数量，用于寻找“第 N 相似”
        # 在这个策略中，由于质心会移动，我们每次动态计算最相似的簇
        # 但为了防止无限死循环，我们记录每个样本被“拒绝/踢出”的次数
        attempts = np.zeros(m, dtype=int)

        # 预计算所有点与初始中心的相似度矩阵，减少循环内的重复计算
        # 注意：质心会随样本加入改变，这里仅作初步参考或动态更新

        while unassigned_queue:
            q_idx = unassigned_queue.popleft()
            q_emb = embeddings[q_idx]

            # 计算当前 q_idx 与所有簇中心的相似度
            # Centroid = sum / count
            centroids = np.array([cluster_sums[i] / len(clusters[i]) for i in range(n)])
            sims = np.dot(centroids, q_emb)

            # 按相似度从高到低排序索引
            # 找到该样本尚未尝试过的、最相似的簇
            sorted_indices = np.argsort(-sims)
            target_h = sorted_indices[attempts[q_idx]]

            # 尝试进入簇 target_h
            if len(clusters[target_h]) < k:
                # 方案 A：簇未满，直接进入
                clusters[target_h].append(q_idx)
                cluster_sums[target_h] += q_emb
            else:
                # 方案 B：簇已满，发生竞争
                current_members = clusters[target_h]
                all_candidates = current_members + [q_idx]
                cand_embs = embeddings[all_candidates]

                # 计算这 k+1 个样本与当前簇中心的相似度
                # (也可以使用包含 q 之后的临时新中心，这里采用当前中心以保证稳定性)
                current_centroid = centroids[target_h]
                member_sims = np.dot(cand_embs, current_centroid)

                # 找到最不相似（点积最小）的样本索引
                kick_out_local_idx = np.argmin(member_sims)
                kick_out_global_idx = all_candidates[kick_out_local_idx]

                if kick_out_global_idx == q_idx:
                    # 如果被踢出的是自己，增加尝试次数，回队列寻找下一个簇
                    attempts[q_idx] += 1
                    if attempts[q_idx] < n:
                        unassigned_queue.append(q_idx)
                    else:
                        # 兜底：如果尝试了所有簇都被踢（理论上平衡状态不应发生），强制进入最不差的一个
                        # 这里简单处理：暂存，最后处理残余
                        pass
                else:
                    # 如果踢出了别人
                    # 1. 更新簇信息
                    clusters[target_h].remove(kick_out_global_idx)
                    clusters[target_h].append(q_idx)
                    # 2. 更新累加向量
                    cluster_sums[target_h] = cluster_sums[target_h] - embeddings[kick_out_global_idx] + q_emb
                    # 3. 被踢出的人回队列
                    attempts[kick_out_global_idx] += 1
                    unassigned_queue.append(kick_out_global_idx)

        # ================= 阶段二：分配残余 (如果有) =================
        # 处理 m % k 剩下的那部分样本 (即 len(unassigned_queue) 无法处理的部分)
        # 上面的循环会处理掉前 n*k 个样本。
        all_assigned = [idx for cluster in clusters for idx in cluster]
        remaining = list(set(range(m)) - set(all_assigned))

        if remaining:
            final_centroids = np.array([cluster_sums[i] / len(clusters[i]) for i in range(n)])
            rem_embs = embeddings[remaining]
            sim_matrix = np.dot(rem_embs, final_centroids.T)
            best_clusters = np.argmax(sim_matrix, axis=1)

            for q_idx, h_idx in zip(remaining, best_clusters):
                clusters[h_idx].append(q_idx)

        # ================= 格式化输出 =================
        # 强制将簇 ID 和簇内的每一个样本索引转换为 Python 原生的 int 类型
        clusters_by_index = {
            int(i): [int(idx) for idx in clusters[i]]
            for i in range(n)
        }

        # 计算簇中心 (聚类中心保持为 numpy array 即可)
        cluster_centers = {
            int(i): np.mean(embeddings[indices], axis=0)
            for i, indices in clusters_by_index.items()
        }

        return clusters_by_index, cluster_centers
class CompetitiveBalSimKMPPNew(BalancedSimKMeansPP):
    """
    竞争性平衡聚类算法。在CompetitiveBalSimKMPP上修改
    继承自 BalancedSimKMeansPP，保留其初始化优势。

    策略：
    1. 每个样本尝试进入最相似的簇。
    2. 若簇满员，比较簇内所有样本（k+1个），剔除与中心点积相似度最低的一个。
    3. 被剔除的样本继续寻找下一个最相似的簇，直到所有样本分配完毕。
    """
    def __init__(self, evict_cur_center=True, **kwargs):
        super().__init__(**kwargs)
        self.evict_cur_center = evict_cur_center  # 在计算是否驱逐时，是否使用固定的当前簇中心。False表示使用临时新中心(即除去q_j后的k个样本的中心)。True表示使用当前中心
        print(f"evict_cur_center: {self.evict_cur_center} 在计算是否驱逐时，是否使用固定的当前簇中心。"
              f"False表示使用临时新中心(即除去q_j后的k个样本的中心)。True表示直接使用当前中心")

    def cluster(self, embeddings):
        """
        覆盖父类的 cluster 方法，实现竞争剔除逻辑。
        """
        m = len(embeddings)
        k = self.split_threshold
        n = m // k  # 簇的数量

        if n == 0: return {0: list(range(m))}, {0: np.mean(embeddings, axis=0)}

        rng = np.random.default_rng(self.random_state)

        # 1. 初始化种子 (复用父类逻辑)
        if self.eucl_dist_init:
            seed_indices = self._kmeans_plusplus_init_eucl(embeddings, n, rng)
        else:
            seed_indices = self._kmeans_plusplus_init_dot(embeddings, n, rng)

        # 初始化簇中心 (Centroids) 和 簇成员
        # 我们需要维护簇内样本索引，以及为了加速计算维护一个累加向量 (sum_vec)
        clusters = [[] for _ in range(n)]
        cluster_sums = embeddings[seed_indices].copy()

        # 初始状态：种子样本已经占据了位置
        assigned_mask = np.zeros(m, dtype=bool)
        for i, idx in enumerate(seed_indices):
            clusters[i].append(idx)
            assigned_mask[idx] = True

        # 待分配队列：所有非种子的样本。塞不进去的不放在这里面，直接在while后统一获取remaining
        unassigned_queue = deque(np.where(~assigned_mask)[0])

        # 记录每个样本已经尝试过的簇的数量，用于寻找“第 N 相似”
        # 在这个策略中，由于质心会移动，我们每次动态计算最相似的簇
        # 但为了防止无限死循环，我们记录每个样本被“拒绝/踢出”的次数
        attempts = np.zeros(m, dtype=int)

        # 预计算所有点与初始中心的相似度矩阵，减少循环内的重复计算
        # 注意：质心会随样本加入改变，这里仅作初步参考或动态更新

        while unassigned_queue and any(len(cluster) < k for cluster in clusters):
            q_idx = unassigned_queue.popleft()
            q_emb = embeddings[q_idx]

            if attempts[q_idx] >= n:
                # 若已尝试完所有簇，则跳过
                continue

            # 计算当前 q_idx 与所有簇中心的相似度
            # Centroid = sum / count
            centroids = np.array([cluster_sums[i] / len(clusters[i]) for i in range(n)])
            sims = np.dot(centroids, q_emb)

            # 按相似度从高到低排序索引
            # 找到该样本尚未尝试过的、最相似的簇
            sorted_indices = np.argsort(-sims)
            target_h = sorted_indices[attempts[q_idx]]

            # 尝试进入簇 target_h
            if len(clusters[target_h]) < k:
                # 方案 A：簇未满，直接进入
                clusters[target_h].append(q_idx)
                cluster_sums[target_h] += q_emb
            else:
                # 方案 B：簇已满，发生竞争
                current_members = clusters[target_h]
                all_candidates = current_members + [q_idx]
                cand_embs = embeddings[all_candidates]  # 当前成员和当前样本的嵌入向量

                # 计算这 k+1 个样本与当前簇中心的相似度
                # (也可以使用包含 q 之后的临时新中心，这里采用当前中心以保证稳定性)
                if self.evict_cur_center:
                    # 旧逻辑：统一使用当前簇中心做比较
                    current_centroid = centroids[target_h]
                    member_sims = np.dot(cand_embs, current_centroid)
                else:
                    # 新逻辑：对每个候选x，使用“除x之外其余样本”的中心来比较
                    # candidate set 大小为 k+1，因此分母至少为1
                    sum_all = np.sum(cand_embs, axis=0, keepdims=True)
                    other_centroids = (sum_all - cand_embs) / max(len(all_candidates) - 1, 1)
                    member_sims = np.sum(cand_embs * other_centroids, axis=1)

                # 找到最不相似（点积最小）的样本索引
                kick_out_local_idx = np.argmin(member_sims)
                kick_out_global_idx = all_candidates[kick_out_local_idx]

                if kick_out_global_idx == q_idx:
                    # 如果被踢出的是自己，增加尝试次数，回队列寻找下一个簇
                    attempts[q_idx] += 1
                    unassigned_queue.append(q_idx)

                else:
                    # 如果踢出了别人
                    # 1. 更新簇信息
                    clusters[target_h].remove(kick_out_global_idx)
                    clusters[target_h].append(q_idx)
                    # 2. 更新累加向量
                    cluster_sums[target_h] = cluster_sums[target_h] - embeddings[kick_out_global_idx] + q_emb
                    # 3. 被踢出的人回队列
                    attempts[kick_out_global_idx] += 1
                    unassigned_queue.append(kick_out_global_idx)

        # ================= 阶段二：分配残余 (如果有) =================
        # 处理 m % k 剩下的那部分样本 (即 len(unassigned_queue) 无法处理的部分)
        # 上面的循环会处理掉前 n*k 个样本。
        all_assigned = [idx for cluster in clusters for idx in cluster]
        remaining = list(set(range(m)) - set(all_assigned))

        if remaining:
            final_centroids = np.array([cluster_sums[i] / len(clusters[i]) for i in range(n)])
            rem_embs = embeddings[remaining]
            sim_matrix = np.dot(rem_embs, final_centroids.T)
            best_clusters = np.argmax(sim_matrix, axis=1)

            for q_idx, h_idx in zip(remaining, best_clusters):
                clusters[h_idx].append(q_idx)

        # ================= 格式化输出 =================
        # 强制将簇 ID 和簇内的每一个样本索引转换为 Python 原生的 int 类型
        clusters_by_index = {
            int(i): [int(idx) for idx in clusters[i]]
            for i in range(n)
        }

        # 计算簇中心 (聚类中心保持为 numpy array 即可)
        cluster_centers = {
            int(i): np.mean(embeddings[indices], axis=0)
            for i, indices in clusters_by_index.items()
        }

        return clusters_by_index, cluster_centers

class ComSimCluster(BalancedSimKMeansPP):
    """
    弱于CompetitiveBalSimKMPP约0.5%
    对于队列中的q，如果簇已满，那么就从k+1个中踢出最不相似的。
    如果踢出者就是q自己，那么让他直接去继续找次相似的簇尝试加入（现在是append到队列，得等到最后）；
    如果踢出者是原成员，那就append到队列。这样取消对attempts[q]的依赖。

    同时，原代码没有做好当m无法整除k的处理，帮我把while条件改成，当还有簇没有达到k个时，执行循环。
    当簇都满了（达到k个），就进入现在的这个兜底，即any remaining unassigned queries are directly allocated to their most similar clusters.
    """
    def cluster(self, embeddings):
        """
        瑕嗙洊鐖剁被鐨?cluster 鏂规硶锛屽疄鐜扮珵浜夊墧闄ら€昏緫銆?
        """
        m = len(embeddings)
        if m == 0:
            return {}, {}

        k = self.split_threshold
        if k <= 0:
            raise ValueError("split_threshold must be > 0")

        n = m // k  # 需要先填满的簇数量
        if n == 0:
            return {0: list(range(m))}, {0: np.mean(embeddings, axis=0)}

        rng = np.random.default_rng(self.random_state)
        if self.eucl_dist_init:
            seed_indices = self._kmeans_plusplus_init_eucl(embeddings, n, rng)
        else:
            seed_indices = self._kmeans_plusplus_init_dot(embeddings, n, rng)

        clusters = [[] for _ in range(n)]
        cluster_sums = embeddings[seed_indices].copy()

        assigned_mask = np.zeros(m, dtype=bool)
        for i, idx in enumerate(seed_indices):
            clusters[i].append(idx)
            assigned_mask[idx] = True

        unassigned_queue = deque(np.where(~assigned_mask)[0])

        # 阶段一：仅在仍有簇未达到 k 时执行竞争式填充
        while unassigned_queue and any(len(cluster) < k for cluster in clusters):
            q_idx = unassigned_queue.popleft()
            q_emb = embeddings[q_idx]

            centroids = np.array([cluster_sums[i] / len(clusters[i]) for i in range(n)])
            sims = np.dot(centroids, q_emb)
            sorted_indices = np.argsort(-sims)

            placed = False
            for target_h in sorted_indices:
                if len(clusters[target_h]) < k:
                    clusters[target_h].append(q_idx)
                    cluster_sums[target_h] += q_emb
                    placed = True
                    break

                current_members = clusters[target_h]
                all_candidates = current_members + [q_idx]
                member_sims = np.dot(embeddings[all_candidates], centroids[target_h])

                kick_out_local_idx = np.argmin(member_sims)
                kick_out_global_idx = all_candidates[kick_out_local_idx]

                if kick_out_global_idx == q_idx:
                    # q 在该簇竞争失败，立刻尝试次相似簇
                    continue

                # q 竞争成功：替换掉被踢出的原成员
                clusters[target_h].remove(kick_out_global_idx)
                clusters[target_h].append(q_idx)
                cluster_sums[target_h] = cluster_sums[target_h] - embeddings[kick_out_global_idx] + q_emb
                unassigned_queue.append(kick_out_global_idx)
                placed = True
                break

            if not placed:
                # 该样本在当前轮对所有簇竞争失败，放回队列等待后续质心变化后再试
                unassigned_queue.append(q_idx)

        # 阶段二：簇都达到 k 后，将剩余样本直接分配到最相似簇
        all_assigned = [idx for cluster in clusters for idx in cluster]
        assigned_set = set(all_assigned)
        remaining = [idx for idx in range(m) if idx not in assigned_set]

        if remaining:
            final_centroids = np.array([cluster_sums[i] / len(clusters[i]) for i in range(n)])
            rem_embs = embeddings[remaining]
            sim_matrix = np.dot(rem_embs, final_centroids.T)
            best_clusters = np.argmax(sim_matrix, axis=1)

            for q_idx, h_idx in zip(remaining, best_clusters):
                clusters[h_idx].append(q_idx)

        clusters_by_index = {
            int(i): [int(idx) for idx in clusters[i]]
            for i in range(n)
        }

        cluster_centers = {
            int(i): np.mean(embeddings[indices], axis=0)
            for i, indices in clusters_by_index.items()
        }

        return clusters_by_index, cluster_centers


class KMeansCluster:
    """
    基于 sklearn KMeans 的聚类器，接口与现有聚类器保持一致。
    """

    def __init__(self, split_threshold=30, assign_noise=True, random_state=42):
        """
        :param split_threshold: 用于决定 K 的阈值，K = n_samples // split_threshold
        :param assign_noise: 为兼容现有调用保留，KMeans 不使用该参数
        :param random_state: 随机种子
        """
        self.split_threshold = split_threshold
        self.assign_noise = assign_noise
        self.random_state = random_state

    def cluster(self, embeddings):
        """
        :param embeddings: np.ndarray, shape (n_samples, n_features)
        :return:
            clusters_idxs: dict, 键为簇标签，值为样本索引列表
            cluster_centers: dict, 键为簇标签，值为簇中心向量
        """
        n_samples = len(embeddings)
        if n_samples == 0:
            return {}, {}
        if self.split_threshold <= 0:
            raise ValueError("split_threshold must be > 0 for KMeansCluster")

        k = max(1, n_samples // self.split_threshold)
        k = min(k, n_samples)
        print(f"KMeans params: n_clusters={k}, random_state={self.random_state}")

        clusterer = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
        labels = clusterer.fit_predict(embeddings)

        clusters_by_index = defaultdict(list)
        for i, label in enumerate(labels):
            clusters_by_index[int(label)].append(i)

        cluster_centers = {
            int(label): clusterer.cluster_centers_[int(label)]
            for label in clusters_by_index.keys()
        }
        return dict(clusters_by_index), cluster_centers


class AgglomerativeCluster:
    """
    基于 Agglomerative Clustering 的聚类器，接口与现有聚类器保持一致。
    使用 cosine + average linkage，并固定簇数 K = n_samples // split_threshold。

    """

    def __init__(self, split_threshold=30, assign_noise=True, random_state=42):
        """
        :param split_threshold: 用于决定簇数的阈值，K = n_samples // split_threshold
        :param assign_noise: 为兼容现有调用保留，Agglomerative 不使用该参数
        :param random_state: 为兼容现有调用保留，Agglomerative 不使用该参数
        """
        self.split_threshold = split_threshold
        self.assign_noise = assign_noise
        self.random_state = random_state

    def cluster(self, embeddings):
        """
        :param embeddings: np.ndarray, shape (n_samples, n_features)
        :return:
            clusters_idxs: dict, 键为簇标签，值为样本索引列表
            cluster_centers: dict, 键为簇标签，值为簇中心向量
        """
        n_samples = len(embeddings)
        if n_samples == 0:
            return {}, {}
        if self.split_threshold <= 0:
            raise ValueError("split_threshold must be > 0 for AgglomerativeCluster")
        if n_samples == 1:
            return {0: [0]}, {0: embeddings[0]}

        k = max(1, n_samples // self.split_threshold)
        k = min(k, n_samples)
        print(f"Agglomerative params: linkage=average, metric=cosine, n_clusters={k}")

        # sklearn新版本使用metric，旧版本使用affinity
        try:
            clusterer = AgglomerativeClustering(
                n_clusters=k,
                metric='cosine',
                linkage='average',
                distance_threshold=None
            )
        except TypeError:
            clusterer = AgglomerativeClustering(
                n_clusters=k,
                affinity='cosine',
                linkage='average',
                distance_threshold=None
            )

        labels = clusterer.fit_predict(embeddings)

        clusters_by_index = defaultdict(list)
        for i, label in enumerate(labels):
            clusters_by_index[int(label)].append(i)

        cluster_centers = {
            int(label): embeddings[idxs].mean(axis=0)
            for label, idxs in clusters_by_index.items()
        }
        return dict(clusters_by_index), cluster_centers

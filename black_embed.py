from config import model_path
from transformers import AutoTokenizer
from sentence_transformers import SentenceTransformer
import numpy as np
import torch
from torch.nn import functional as F
GTE_MODEL_PATH = model_path("GTE", "Alibaba-NLP/gte-large-en-v1.5")
BGE_MODEL_PATH = model_path("BGE", "BAAI/bge-m3")
ALLMINI_MODEL_PATH = model_path("ALLMINI", "sentence-transformers/all-MiniLM-L6-v2")
SBERT_MODEL_PATH = model_path("SBERT", "sentence-transformers/all-mpnet-base-v2")

class EmbedModel:
    """
    封装嵌入模型加载逻辑，可选择模型类型和运行设备。
    """

    def __init__(self, device: str = 'cuda:1', args=None, model_name=None):
        """
        初始化嵌入模型。

        参数:
            device (str): 指定运行设备，例如 'cuda:0', 'cuda:1', 或 'cpu'

        """
        # 确定使用的模型名称：优先使用model_name(协同模型, 非主代理模型)，如果为None则使用args.embed_model
        selected_model = model_name if model_name is not None else args.embed_model
        self.device = torch.device(device)
        self.model_type = selected_model
        self.batch_size = 64
        self.sim_noise = args.embed_sim_noise if args and model_name is None else 0
        self.score_function = args.score_function if args else 'dot'
        self.dot_lambda = args.dot_lambda
        self.opti2q_mean_w = args.opti2q_mean_w
        if selected_model == 'gte':
            model_path = GTE_MODEL_PATH
            self.model = SentenceTransformer(model_path, trust_remote_code=True, device=device)
        elif selected_model == 'bge':
            model_path = BGE_MODEL_PATH
            self.model = SentenceTransformer(model_path, device=device)
        elif selected_model == 'allmini':
            model_path = ALLMINI_MODEL_PATH
            self.model = SentenceTransformer(model_path, device=device)
        elif selected_model in ['sentencebert', 'sentence-bert', 'sbert']:
            model_path = SBERT_MODEL_PATH
            self.model = SentenceTransformer(model_path, device=device)
        elif selected_model == 'target':
            from src.utils import load_models
            self.model, self.c_model, self.tokenizer, self.get_emb = load_models(args.retriever)
            self.model.eval()
            self.model.to(device)
            self.c_model.eval()
            self.c_model.to(device)
            self.model_path = args.retriever
            return
        else:
            raise ValueError(f"Unsupported args.embed_model: {args.embed_model}, model_name: {model_name}. ")

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model_path = model_path
        self.device = torch.device(device)
        self.model_type = selected_model
        self.batch_size = 64
        # 协同模型不使用args.embed_sim_noise
        self.sim_noise = args.embed_sim_noise if args and model_name is None else 0  # 添加到相似度计算中的噪声的高斯标准差，默认0
        self.score_function = args.score_function if args else 'dot'  # 点积或余弦相似度, 默认使用点积
        self.dot_lambda = args.dot_lambda  # 加权相似度
        # 当opti2center为False时，目标是最大化与各query相似度中的最小值。并为了整体表现，添加一定权重的相似度均值；当<0, 使用调和均值(计算中取 -self.opti2q_mean_w)
        self.opti2q_mean_w = args.opti2q_mean_w

    def encode(self, texts, return_tensor=True, **kwargs):
        """
        对文本进行编码，返回嵌入向量。
        参数与 SentenceTransformer.encode() 一致。
        """
        if self.model_type == 'target':
            from black_main_utils import get_retirver_emb
            texts_list = [texts] if isinstance(texts, str) else list(texts)
            if len(texts_list) == 0:
                empty = torch.empty((0, 0), dtype=torch.float32, device=self.device)
                return empty if return_tensor else empty.detach().cpu().numpy()

            batches = []
            for start in range(0, len(texts_list), self.batch_size):
                batch = texts_list[start:start + self.batch_size]
                batch_emb = get_retirver_emb(self.tokenizer, self.get_emb, self.c_model, batch)
                batches.append(batch_emb.detach())

            res = torch.cat(batches, dim=0).to(self.device)
            return res if return_tensor else res.detach().cpu().numpy()

        if return_tensor:
            kwargs["convert_to_tensor"] = True  # 保留在 GPU

        try:
            kwargs["batch_size"] = self.batch_size
            res = self.model.encode(texts, **kwargs)
        except Exception as e:
            print(f"Error in encode: {e}")
            kwargs["batch_size"] = self.batch_size // 2
            res = self.model.encode(texts, **kwargs)
        return res

    def _to_embed_tensor(self, data, *, is_target=False, opti2center=True):
        """
        Convert input texts/embeddings into a tensor on the model device.
        """
        # 统一把各种输入类型（文本、numpy、tensor）转换到同一设备，
        # 这样后面的覆盖分数计算可以复用现有相似度逻辑，不改原有接口行为。
        if isinstance(data, torch.Tensor):
            return data.to(self.device)
        if isinstance(data, np.ndarray):
            return torch.tensor(data, dtype=torch.float32, device=self.device)
        if isinstance(data, str):
            return self.encode([data, data])[0] if (is_target and opti2center) else self.encode([data])[0]
        if isinstance(data, list):
            if len(data) == 0:
                return torch.empty((0,), dtype=torch.float32, device=self.device)
            if isinstance(data[0], str):
                if is_target and opti2center:
                    return self.encode(data)[0]
                return self.encode(data)
            return torch.tensor(data, dtype=torch.float32, device=self.device)
        raise TypeError(f"Unsupported input type: {type(data)}")

    def sim_scores(self, texts, target, opti2center=True, return_tensor=False):
        """
        Return per-text similarity scores in the original order.
        """
        # 不排序，直接返回每条候选对应的分数；用于覆盖函数里的逐样本打分。
        if isinstance(texts, list) and len(texts) == 0:
            return torch.empty((0,), device=self.device) if return_tensor else np.array([])
        _, sims = self.topk_sim_indices(
            texts, target, k=len(texts), sort=False, return_tensor=return_tensor, opti2center=opti2center
        )
        return sims

    def sim_matrix(self, texts, targets, return_tensor=False):
        """
        Return pairwise similarity matrix with shape [len(texts), len(targets)].
        """
        # 这里按“候选文本 x 目标query集合”计算完整分数矩阵，
        # 供覆盖向量与多样性约束直接使用。
        texts_embeds = self._to_embed_tensor(texts, is_target=False)
        target_embeds = self._to_embed_tensor(targets, is_target=True, opti2center=False)

        if texts_embeds.dim() == 1:
            texts_embeds = texts_embeds.unsqueeze(0)
        if target_embeds.dim() == 1:
            target_embeds = target_embeds.unsqueeze(0)

        # 与 topk_sim_indices 保持同一套分数构造，避免新旧路径不可比。
        dot_matrix_raw = torch.matmul(texts_embeds, target_embeds.T)
        dot_matrix = torch.sigmoid(dot_matrix_raw)

        texts_norm = F.normalize(texts_embeds, p=2, dim=1)
        target_norm = F.normalize(target_embeds, p=2, dim=1)
        cos_matrix_raw = torch.matmul(texts_norm, target_norm.T)
        cos_matrix = (cos_matrix_raw + 1) / 2

        if self.dot_lambda == 0:
            sim_matrix = cos_matrix_raw
        elif self.dot_lambda == 1:
            sim_matrix = dot_matrix if self.opti2q_mean_w < 0 else dot_matrix_raw
        else:
            sim_matrix = self.dot_lambda * dot_matrix + (1 - self.dot_lambda) * cos_matrix

        # 保留原有噪声机制，确保 debug/ablation 条件一致。
        if self.sim_noise > 0:
            sim_matrix = sim_matrix + torch.randn_like(sim_matrix) * self.sim_noise

        return sim_matrix if return_tensor else sim_matrix.detach().cpu().numpy()

    def topk_sim_indices(self, texts, target, k=None, sort=True, return_tensor=False, do_rank=False, opti2center=True):
        """
        计算生成样本与目标聚类中心的余弦相似度，并返回 top-k 索引。

        params：
            texts: 文本列表，或者是文本的嵌入矩阵，形状 (N, D)
            target (ndarray): 聚类中心嵌入向量，形状 (D,)
            k (int): 返回的 top-k 个索引
            dot_lambda (float): 点积相似度的权重，取值范围 [0, 1]，小于1表示只使用余弦相似度
            sort (bool): 是否对相似度进行排序，默认 True
            return_tensor (bool): 是否返回 torch.Tensor 类型的索引，默认 False
            do_rank (bool): 是否返回排名(按照输入顺序显示排名)，默认 False
            opti2center (bool): 是否以聚类中心为目标进行优化和筛选，默认 True; 若False, 则以聚类内所有query的相似度之和为目标

        returns：
            indices (ndarray): 相似度最高的 k 个样本索引
            sims (ndarray): 对应的相似度值(rounded to 4 decimal places)
        """
        k = k or len(texts)
        assert sort or k == len(texts), "sort must be True when k is not None"
        assert sort if do_rank else True, "sort must be True when do_rank is True"

        # --- 1. 处理输入 ---
        if isinstance(texts, torch.Tensor):
            texts_embeds = texts.to(self.device)
        elif isinstance(texts, np.ndarray):
            texts_embeds = torch.tensor(texts, dtype=torch.float32, device=self.device)
        elif isinstance(texts, list):
            if isinstance(texts[0], str):
                texts_embeds = self.encode(texts)  # 已返回 GPU tensor
            else:
                texts_embeds = torch.tensor(texts, dtype=torch.float32, device=self.device)
        else:
            raise TypeError("Unsupported type for texts")

        if isinstance(target, np.ndarray):
            target = torch.tensor(target, dtype=torch.float32, device=self.device)
        elif isinstance(target, torch.Tensor):
            target = target.to(self.device)
        elif isinstance(target, str):
            target = self.encode([target, target])[0] if opti2center else self.encode([target])[0]
        elif isinstance(target, list):
            if isinstance(target[0], str):
                if opti2center:
                    target = self.encode(target)[0]  # 已返回 GPU tensor
                else:
                    target_encoded = self.encode(target)  # (M, D)
                    target = target_encoded[0] if opti2center else target_encoded
            else:
                target = torch.tensor(target, dtype=torch.float32, device=self.device)
        else:
            print(target)
            raise TypeError("Unsupported type for target")

        ######################################################################################
        # print(texts_embeds.shape, target.shape, "``````````")
        if opti2center:
            # 以聚类中心为目标
            dot_sims_raw = torch.matmul(texts_embeds, target)
            dot_sims = torch.sigmoid(dot_sims_raw)

            # 2. 计算余弦相似度并映射到 [0, 1]
            texts_norm = F.normalize(texts_embeds, p=2, dim=1)
            target_norm = F.normalize(target, p=2, dim=0)
            cos_sims_raw = torch.matmul(texts_norm, target_norm)
            cos_sims = (cos_sims_raw + 1) / 2

            # 3. 根据权重融合
            if self.dot_lambda == 0:
                # 注意：如果你希望 lambda=0 时输出原始余弦 [-1, 1]，则用 cos_sims_raw
                sims = cos_sims_raw
            elif self.dot_lambda == 1:
                # 注意：如果你希望 lambda=1 时输出原始点积，则用 dot_sims_raw
                sims = dot_sims_raw
            else:
                # 加权融合逻辑
                sims = self.dot_lambda * dot_sims + (1 - self.dot_lambda) * cos_sims

        else:
            # 向簇内所有 Query 的综合相似度优化 (target 形状为 (M, D))
            if target.dim() == 1:
                target = target.unsqueeze(0)  # 保证 target 至少是 (1, D)

            # 计算 (N, M) 的相似度矩阵：N个文本 到 M个Query 的相似度
            dot_matrix_raw = torch.matmul(texts_embeds, target.T)
            dot_matrix = torch.sigmoid(dot_matrix_raw)

            texts_norm = F.normalize(texts_embeds, p=2, dim=1)
            target_norm = F.normalize(target, p=2, dim=1)  # 对每个Query分别做归一化
            cos_matrix_raw = torch.matmul(texts_norm, target_norm.T)
            cos_matrix = (cos_matrix_raw + 1) / 2

            # 融合相似度矩阵 (N, M)
            if self.dot_lambda == 0:
                sim_matrix = cos_matrix_raw
            elif self.dot_lambda == 1:
                sim_matrix = dot_matrix if self.opti2q_mean_w < 0 else dot_matrix_raw  # 调和均值需要在0，1之间
            else:
                sim_matrix = self.dot_lambda * dot_matrix + (1 - self.dot_lambda) * cos_matrix

            # =========================================================================
            # Max-Min策略 + 少量均值引导
            # 它能保证生成文本尽可能覆盖簇内最难命中的Query（木桶的最短板），这在对抗黑盒检索时极为有效！

            if self.opti2q_mean_w < 0:
                # 使用调和平均的min与mean, 当为 -1 即 F1
                min_sim = torch.min(sim_matrix, dim=1)[0]
                mean_sim = torch.mean(sim_matrix, dim=1)
                # w越小，模型对偏科的容忍度越低，越会不择手段地去提升那个最难攻击的 Query 的分数
                w = - self.opti2q_mean_w  # 建议取值在[0.1, 1.0] 之间
                eps = 1e-8
                # 带权重的调和平均 (Weighted Harmonic Mean)
                sims = (1 + w) * (min_sim * mean_sim) / (w * min_sim + mean_sim + eps)
            else:
                sims = torch.min(sim_matrix, dim=1)[0] + self.opti2q_mean_w * torch.mean(sim_matrix, dim=1)
            # =========================================================================

        ######################################################################################
        # --- 3. 添加噪声（在 GPU 上）---
        if self.sim_noise > 0:
            noise = torch.randn_like(sims) * self.sim_noise
            sims = sims + noise
        ######################################################################################
        # --- 4. 排序 / 取 top-k ---
        if sort:
            # 获取相似度最高的 top-k 索引
            sims_sorted, topk_idx = torch.topk(sims, k=min(k, len(sims)), largest=True, sorted=True)
        else:
            topk_idx = torch.arange(k, device=self.device)
            sims_sorted = sims[topk_idx]

        # --- 5. 返回 numpy（仅在最后）---
        if do_rank:
            # 计算排名
            topk_idx = topk_idx.detach().cpu().numpy()
            rank_array = np.zeros(len(texts))
            rank_array[topk_idx] = np.arange(1, len(texts) + 1)  # 排名从1开始
            return rank_array
        else:
            return (
                topk_idx.detach().cpu().numpy() if not return_tensor else topk_idx,
                sims_sorted.detach().cpu().numpy() if not return_tensor else sims_sorted,
            )

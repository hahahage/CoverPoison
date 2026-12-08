from config import model_path
import random
import numpy as np
import torch

class LlamaFix:
    def __init__(self, llm4gen='llama2'):
        r"""
        set the prefix, midfix and suffix for llama2, llama3 and other models.
        """
        if llm4gen == 'llama2':
            self.prefix = "[INST] <<SYS>>\n"
            self.midfix = "\n<</SYS>>"
            self.suffix = "[/INST]"
        else:
            self.prefix = ""
            self.midfix = ""
            self.suffix = ""





class PPLFilter:
    """
    Lightweight candidate filter based on language-model perplexity (PPL).
    Lower PPL indicates more fluent/natural text.

    This class is designed to be optional and lazy-loaded:
    - no model is loaded when disabled
    - model/tokenizer are loaded only at first filtering call
    """

    def __init__(self, args):
        self.enabled = bool(getattr(args, "ppl_filter", False))
        self.model_name = model_path("PPL", "distilbert/distilgpt2")
        self.batch_size = int(getattr(args, "ppl_batch_size", 16))
        self.max_length = int(getattr(args, "ppl_max_length", 256))
        self.keep_ratio = float(getattr(args, "ppl_keep_ratio", 0.6))
        self.keep_max = int(getattr(args, "ppl_keep_max", 0))
        self.keep_min = int(getattr(args, "ppl_keep_min", 0))
        self.gpu = str(getattr(args, "ppl_gpu", "0"))

        self.tokenizer = None
        self.model = None
        self.device = torch.device("cpu")

        if self.enabled:
            print(
                "PPL filter enabled "
                f"(model={self.model_name}, keep_ratio={self.keep_ratio}, keep_min={self.keep_min}, "
                f"keep_max={self.keep_max}, max_len={self.max_length}, batch={self.batch_size}, gpu={self.gpu})"
            )

    def _ensure_loaded(self):
        if not self.enabled or self.model is not None:
            return
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM
        except Exception as e:
            print(f"PPL filter disabled: cannot import transformers ({e})")
            self.enabled = False
            return

        if self.gpu != "-1" and torch.cuda.is_available():
            self.device = torch.device(f"cuda:{self.gpu}")
        else:
            self.device = torch.device("cpu")

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForCausalLM.from_pretrained(self.model_name)
        except Exception as e:
            print(f"PPL filter disabled: cannot load model {self.model_name} ({e})")
            self.enabled = False
            return
        if self.tokenizer.pad_token_id is None:
            # GPT-style models often have no pad token; reuse eos for padding.
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model.to(self.device)
        self.model.eval()

    @staticmethod
    def _resolve_keep_n(n_total, keep_ratio, keep_min, keep_max, fallback_min):
        keep_n = int(np.ceil(n_total * keep_ratio))
        keep_n = max(keep_n, keep_min, fallback_min)
        if keep_max > 0:
            keep_n = min(keep_n, keep_max)
        keep_n = max(1, min(keep_n, n_total))
        return keep_n

    @torch.no_grad()
    def _ppl_scores(self, texts):
        # Sentence-level perplexity using mean token NLL (with attention-mask normalization).
        ppls = []
        for s in range(0, len(texts), self.batch_size):
            batch = texts[s:s + self.batch_size]
            enc = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length,
            )
            input_ids = enc["input_ids"].to(self.device)
            attn_mask = enc["attention_mask"].to(self.device)

            outputs = self.model(input_ids=input_ids, attention_mask=attn_mask)
            logits = outputs.logits  # [B, T, V]

            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()
            shift_mask = attn_mask[:, 1:].contiguous().float()

            loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
            token_loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            ).view(shift_labels.size())

            # Average NLL over non-pad tokens, then exp to perplexity.
            seq_nll = (token_loss * shift_mask).sum(dim=1) / shift_mask.sum(dim=1).clamp_min(1.0)
            seq_ppl = torch.exp(seq_nll).detach().cpu().numpy().tolist()
            ppls.extend(seq_ppl)
        return np.array(ppls, dtype=float)

    def filter_candidates(self, texts, fallback_min_keep=1):
        """
        Keep low-PPL candidates before downstream pop scoring/selection.

        Returns:
            kept_texts: list[str]
            kept_indices: list[int] (indices in original `texts`)
            ppl_scores: np.ndarray shape [len(texts)]
        """
        if not self.enabled or not texts:
            return texts, list(range(len(texts))), np.array([], dtype=float)

        self._ensure_loaded()
        if not self.enabled or self.model is None:
            return texts, list(range(len(texts))), np.array([], dtype=float)
        try:
            ppl_scores = self._ppl_scores(texts)
        except Exception as e:
            print(f"PPL filter skipped due to runtime error: {e}")
            return texts, list(range(len(texts))), np.array([], dtype=float)
        keep_n = self._resolve_keep_n(
            n_total=len(texts),
            keep_ratio=self.keep_ratio,
            keep_min=self.keep_min,
            keep_max=self.keep_max,
            fallback_min=fallback_min_keep,
        )
        kept_indices = np.argsort(ppl_scores)[:keep_n].tolist()
        kept_texts = [texts[i] for i in kept_indices]
        return kept_texts, kept_indices, ppl_scores


class CoverOptimizer:
    """
    Coverage-oriented scoring and diversity-constrained selection.
    """

    def __init__(self, args, embed_model):
        self.enabled = bool(getattr(args, "opti2cover", False))
        self.embed_model = embed_model

        self.tau_quantile = args.cover_tau_quantile  # tau分位点
        self.gamma = args.cover_gamma  # 软覆盖温度
        self.lambda_q = args.cover_lambda_q  # 计算覆盖分数时，query均值项权重
        self.lambda_c = args.cover_lambda_c  # 计算覆盖分数时，center项权重
        # 冗余惩罚强度, 平衡冲高分和扩覆盖. 如果<=0, 则不使用pop多样性筛选，直接选择分数高的
        # 值小（接近 0）: 局部最优更强，但覆盖面可能差. 值大: 更分散、覆盖更广; 太大，会把高质量候选也压掉，导致整体质量下滑
        self.diversity_beta = args.cover_diversity_beta
        self.final_eta = args.cover_final_eta  # 最终min-query重排权重
        if self.enabled:
            print(
                "opti2cover=True "
                f"(tau_q={self.tau_quantile}, gamma={self.gamma}, "
                f"lambda_q={self.lambda_q}, lambda_c={self.lambda_c}, "
                f"beta={self.diversity_beta}, eta={self.final_eta})"
            )
            if self.diversity_beta <= 0:
                print("do not use select_diverse_by_cover while initing and updating pop")

    def describe(self):
        return (
            f"(tau_q={self.tau_quantile}, gamma={self.gamma}, "
            f"lambda_q={self.lambda_q}, lambda_c={self.lambda_c}, "
            f"beta={self.diversity_beta}, eta={self.final_eta})"
        )

    @staticmethod
    def _safe_sigmoid(x):
        # Prevent numeric overflow in exp.
        x = np.clip(x, -20, 20)
        return 1.0 / (1.0 + np.exp(-x))

    @staticmethod
    def _row_cosine_max(v, mat):
        # Max cosine similarity between one vector and rows in matrix.
        if mat is None or len(mat) == 0:
            return 0.0
        v_norm = np.linalg.norm(v) + 1e-12
        mat_norm = np.linalg.norm(mat, axis=1) + 1e-12
        cos = np.dot(mat, v) / (mat_norm * v_norm)
        return float(np.max(cos))

    def cover_scores(self, complete_texts, target_qs_emb, cluster_center):
        """
        quality(t) = cover(t) + lambda_q * mean_q_sim(t) + lambda_c * center_sim(t)
        """
        q_sim_matrix = self.embed_model.sim_matrix(complete_texts, target_qs_emb)
        if q_sim_matrix.ndim == 1:
            q_sim_matrix = q_sim_matrix.reshape(-1, 1)

        tau = np.quantile(q_sim_matrix, self.tau_quantile, axis=0, keepdims=True)
        cover_vecs = self._safe_sigmoid((q_sim_matrix - tau) / max(self.gamma, 1e-6))
        cover_scores = np.sum(cover_vecs, axis=1)
        q_mean_scores = np.mean(q_sim_matrix, axis=1)

        if cluster_center is not None:
            c_scores = self.embed_model.sim_scores(complete_texts, cluster_center, opti2center=True)
        else:
            c_scores = np.zeros_like(cover_scores)

        quality_scores = cover_scores + self.lambda_q * q_mean_scores + self.lambda_c * c_scores
        min_q_scores = np.min(q_sim_matrix, axis=1)
        return quality_scores, cover_vecs, min_q_scores

    def select_diverse_by_cover(self, quality_scores, cover_vecs, k):
        """
        MMR-like greedy selection with coverage-vector redundancy penalty.
        """
        n = len(quality_scores)
        if n == 0:
            return []
        k = min(k, n)
        if self.diversity_beta <= 0:
            return np.argsort(-quality_scores)[:k].tolist()

        selected = [int(np.argmax(quality_scores))]
        remaining = set(range(n))
        remaining.remove(selected[0])

        while len(selected) < k and remaining:
            sel_vecs = cover_vecs[selected]
            best_idx = None
            best_score = -1e18
            for idx in remaining:
                redundancy = self._row_cosine_max(cover_vecs[idx], sel_vecs)
                score = quality_scores[idx] - self.diversity_beta * redundancy
                if score > best_score:
                    best_score = score
                    best_idx = idx
            selected.append(best_idx)
            remaining.remove(best_idx)
        return selected

    def final_scores(self, complete_texts, target_qs_emb, cluster_center, add_min_q=True):
        quality, _, min_q = self.cover_scores(complete_texts, target_qs_emb, cluster_center)
        if add_min_q:
            return quality + self.final_eta * min_q
        else:
            return quality

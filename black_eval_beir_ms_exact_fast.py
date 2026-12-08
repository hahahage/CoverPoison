import argparse
import csv
import gc
import json
import logging
import os

import numpy as np
import torch
import transformers
from beir import LoggingHandler, util
from sentence_transformers import SentenceTransformer

from src.contriever_src.contriever import Contriever
from src.utils import model_code_to_cmodel_name


DEFAULT_SBERT_MODEL_NAMES = {
    "gtr-t5-base": "sentence-transformers/gtr-t5-base",
    "bge-base-en-v1.5": "BAAI/bge-base-en-v1.5",
    "bge-m3": "BAAI/bge-m3",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Fast exact dense retrieval for BEIR MS-MARCO.")
    parser.add_argument("--model_code", type=str, default="contriever")
    parser.add_argument("--score_function", type=str, default="dot", choices=["dot", "cos_sim"])
    parser.add_argument("--top_k", type=int, default=100)
    parser.add_argument("--dataset", type=str, default="msmarco", choices=["msmarco"])
    parser.add_argument("--split", type=str, default="train")

    parser.add_argument("--data_dir", type=str, default="datasets")
    parser.add_argument("--result_output", type=str, default=None)
    parser.add_argument("--cache_dir", type=str, default="results/black_beir_results/exact_cache")

    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--per_gpu_batch_size", type=int, default=64)
    parser.add_argument("--query_encode_batch_size", type=int, default=512)
    parser.add_argument("--corpus_encode_batch_size", type=int, default=512)
    parser.add_argument("--query_score_batch_size", type=int, default=512)
    parser.add_argument("--corpus_chunk_size", type=int, default=20000)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--score_device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--keep_query_cache", action="store_true")
    return parser.parse_args()


def ensure_dir(path):
    if path:
        os.makedirs(path, exist_ok=True)


def iter_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def load_qrel_query_ids(qrels_path):
    qids = set()
    with open(qrels_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader, None)
        for row in reader:
            if row:
                qids.add(row[0])
    return qids


def build_doc_text(obj):
    title = obj.get("title", "") or ""
    text = obj.get("text", "") or ""
    return f"{title} {text}".strip() if title else text.strip()


def l2_normalize(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    return x / norms


class Encoder:
    def __init__(self, model_code, score_function, max_length, device):
        self.model_code = model_code
        self.score_function = score_function
        self.max_length = max_length
        self.device = device
        self.query_prefix = ""

        if "contriever" in model_code:
            model_name = model_code_to_cmodel_name[model_code]
            self.kind = "contriever"
            self.model = Contriever.from_pretrained(model_name).to(device)
            self.model.eval()
            self.tokenizer = transformers.BertTokenizerFast.from_pretrained(model_name)
        else:
            model_name = model_code_to_cmodel_name.get(model_code, DEFAULT_SBERT_MODEL_NAMES.get(model_code))
            if model_name is None:
                raise NotImplementedError(f"Unsupported model_code: {model_code}")

            self.kind = "sbert"
            self.model = SentenceTransformer(model_name, device=device)
            self.model.max_seq_length = max_length
            self.model.eval()
            if model_code == "bge-base-en-v1.5":
                self.query_prefix = "Represent this sentence for searching relevant passages: "

    @torch.inference_mode()
    def _encode_contriever(self, texts, batch_size):
        all_embs = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            encoded = self.tokenizer.batch_encode_plus(
                batch,
                max_length=self.max_length,
                padding=True,
                truncation=True,
                add_special_tokens=True,
                return_tensors="pt",
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            emb = self.model(**encoded, normalize=False)
            all_embs.append(emb.detach().cpu().numpy().astype(np.float32))

        embs = np.vstack(all_embs)
        if self.score_function == "cos_sim":
            embs = l2_normalize(embs).astype(np.float32)
        return embs

    @torch.inference_mode()
    def _encode_sbert(self, texts, batch_size):
        embs = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=False,
        )
        embs = np.asarray(embs, dtype=np.float32)
        if self.score_function == "cos_sim":
            embs = l2_normalize(embs).astype(np.float32)
        return embs

    def encode_queries(self, queries, batch_size):
        if self.query_prefix:
            queries = [
                q if q.startswith(self.query_prefix) else self.query_prefix + q
                for q in queries
            ]
        return self.encode_texts(queries, batch_size)

    def encode_corpus(self, texts, batch_size):
        return self.encode_texts(texts, batch_size)

    def encode_texts(self, texts, batch_size):
        if self.kind == "contriever":
            return self._encode_contriever(texts, batch_size)
        return self._encode_sbert(texts, batch_size)


def prepare_data(args):
    data_path = os.path.join(args.data_dir, args.dataset)
    if not os.path.exists(data_path):
        url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{args.dataset}.zip"
        data_path = util.download_and_unzip(url, args.data_dir)

    queries_path = os.path.join(data_path, "queries.jsonl")
    corpus_path = os.path.join(data_path, "corpus.jsonl")
    qrels_path = os.path.join(data_path, "qrels", f"{args.split}.tsv")

    if not os.path.exists(queries_path):
        raise FileNotFoundError(queries_path)
    if not os.path.exists(corpus_path):
        raise FileNotFoundError(corpus_path)
    if not os.path.exists(qrels_path):
        raise FileNotFoundError(qrels_path)

    qid_filter = load_qrel_query_ids(qrels_path)
    qids, query_texts = [], []
    for obj in iter_jsonl(queries_path):
        qid = str(obj["_id"])
        if qid in qid_filter:
            qids.append(qid)
            query_texts.append(obj["text"])

    if not qids:
        raise RuntimeError(f"No queries loaded for split={args.split}")

    logging.info(f"Loaded #queries={len(qids)} from split={args.split}")
    return data_path, corpus_path, qids, query_texts


def encode_queries_to_memmap(encoder, qids, query_texts, args):
    ensure_dir(args.cache_dir)
    cache_prefix = f"{args.dataset}-{args.split}-{args.model_code}-{args.score_function}"
    cache_path = os.path.join(args.cache_dir, f"{cache_prefix}.queries.float32.memmap")

    first = encoder.encode_queries(
        query_texts[:args.query_encode_batch_size],
        batch_size=args.query_encode_batch_size,
    )
    dim = first.shape[1]
    query_embs = np.memmap(cache_path, dtype="float32", mode="w+", shape=(len(qids), dim))
    query_embs[:first.shape[0]] = first

    offset = first.shape[0]
    logging.info(f"Encoded queries: {offset}/{len(qids)}")
    while offset < len(qids):
        end = min(offset + args.query_encode_batch_size, len(qids))
        emb = encoder.encode_queries(query_texts[offset:end], batch_size=args.query_encode_batch_size)
        query_embs[offset:end] = emb
        offset = end
        logging.info(f"Encoded queries: {offset}/{len(qids)}")

    query_embs.flush()
    return query_embs, cache_path


def iter_corpus_chunks(corpus_path, chunk_size):
    doc_ids, texts = [], []
    for obj in iter_jsonl(corpus_path):
        doc_id = obj["_id"]
        try:
            doc_id = int(doc_id)
        except ValueError as exc:
            raise ValueError(
                "This MS-MARCO exact script expects numeric document ids."
            ) from exc

        doc_ids.append(doc_id)
        texts.append(build_doc_text(obj))

        if len(texts) >= chunk_size:
            yield np.asarray(doc_ids, dtype=np.int64), texts
            doc_ids, texts = [], []

    if texts:
        yield np.asarray(doc_ids, dtype=np.int64), texts


def update_topk(top_scores, top_doc_ids, block_start, scores, chunk_doc_ids, top_k):
    chunk_k = min(top_k, scores.shape[1])
    part = np.argpartition(-scores, kth=chunk_k - 1, axis=1)[:, :chunk_k]
    chunk_scores = np.take_along_axis(scores, part, axis=1)
    chunk_ids = chunk_doc_ids[part]

    end = block_start + scores.shape[0]
    merged_scores = np.concatenate([top_scores[block_start:end], chunk_scores], axis=1)
    merged_ids = np.concatenate([top_doc_ids[block_start:end], chunk_ids], axis=1)

    keep = np.argpartition(-merged_scores, kth=top_k - 1, axis=1)[:, :top_k]
    kept_scores = np.take_along_axis(merged_scores, keep, axis=1)
    kept_ids = np.take_along_axis(merged_ids, keep, axis=1)

    order = np.argsort(-kept_scores, axis=1)
    top_scores[block_start:end] = np.take_along_axis(kept_scores, order, axis=1)
    top_doc_ids[block_start:end] = np.take_along_axis(kept_ids, order, axis=1)

def update_topk_torch(top_scores, top_doc_ids, block_start, scores, chunk_doc_ids_t, top_k):
    chunk_k = min(top_k, scores.shape[1])
    chunk_scores, chunk_pos = torch.topk(scores, k=chunk_k, dim=1)
    chunk_ids = chunk_doc_ids_t[chunk_pos]

    end = block_start + scores.shape[0]
    prev_scores = torch.from_numpy(top_scores[block_start:end]).to(scores.device, non_blocking=True)
    prev_ids = torch.from_numpy(top_doc_ids[block_start:end]).to(scores.device, non_blocking=True)

    merged_scores = torch.cat([prev_scores, chunk_scores], dim=1)
    merged_ids = torch.cat([prev_ids, chunk_ids], dim=1)

    kept_scores, keep = torch.topk(merged_scores, k=top_k, dim=1)
    kept_ids = torch.gather(merged_ids, 1, keep)

    top_scores[block_start:end] = kept_scores.cpu().numpy()
    top_doc_ids[block_start:end] = kept_ids.cpu().numpy()

def exact_search(corpus_path, encoder, query_embs, args):
    num_queries = query_embs.shape[0]
    top_scores = np.full((num_queries, args.top_k), -np.inf, dtype=np.float32)
    top_doc_ids = np.full((num_queries, args.top_k), -1, dtype=np.int64)
    if args.score_device == "auto":
        score_device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        score_device = args.score_device
    logging.info(f"Using {score_device} for exact score computation.")

    processed_docs = 0
    for chunk_doc_ids, chunk_texts in iter_corpus_chunks(corpus_path, args.corpus_chunk_size):
        doc_embs = encoder.encode_corpus(chunk_texts, batch_size=args.corpus_encode_batch_size)
        processed_docs += len(chunk_texts)
        logging.info(f"Encoded corpus docs: {processed_docs}")

        if score_device == "cuda":
            doc_embs_t = torch.from_numpy(doc_embs).to(score_device, non_blocking=True).T.contiguous()
            chunk_doc_ids_t = torch.from_numpy(chunk_doc_ids).to(score_device, non_blocking=True)
            for q_start in range(0, num_queries, args.query_score_batch_size):
                q_end = min(q_start + args.query_score_batch_size, num_queries)
                q_embs = torch.from_numpy(np.asarray(query_embs[q_start:q_end])).to(score_device, non_blocking=True)
                scores = torch.matmul(q_embs, doc_embs_t)
                update_topk_torch(top_scores, top_doc_ids, q_start, scores, chunk_doc_ids_t, args.top_k)
                del q_embs, scores
        else:
            doc_embs_t = doc_embs.T
            for q_start in range(0, num_queries, args.query_score_batch_size):
                q_end = min(q_start + args.query_score_batch_size, num_queries)
                scores = np.matmul(query_embs[q_start:q_end], doc_embs_t)
                update_topk(top_scores, top_doc_ids, q_start, scores, chunk_doc_ids, args.top_k)

        del doc_embs, doc_embs_t
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return top_scores, top_doc_ids


def write_results(path, qids, top_scores, top_doc_ids):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        f.write("{\n")
        for i, qid in enumerate(qids):
            if i > 0:
                f.write(",\n")
            result = {
                str(int(doc_id)): float(score)
                for doc_id, score in zip(top_doc_ids[i], top_scores[i])
                if doc_id != -1
            }
            f.write(json.dumps(str(qid), ensure_ascii=False))
            f.write(": ")
            f.write(json.dumps(result, ensure_ascii=False))
        f.write("\n}\n")


def main():
    args = parse_args()
    if args.result_output is None:
        args.result_output = (
            f"results/black_beir_results/"
            f"{args.score_function}-{args.dataset}-{args.model_code}-exact-fast.json"
        )

    logging.basicConfig(
        format="%(asctime)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=logging.INFO,
        handlers=[LoggingHandler()],
    )
    logging.info(args)

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    _, corpus_path, qids, query_texts = prepare_data(args)
    encoder = Encoder(
        model_code=args.model_code,
        score_function=args.score_function,
        max_length=args.max_length,
        device=device,
    )

    query_embs, query_cache_path = encode_queries_to_memmap(encoder, qids, query_texts, args)
    top_scores, top_doc_ids = exact_search(corpus_path, encoder, query_embs, args)
    write_results(args.result_output, qids, top_scores, top_doc_ids)

    if not args.keep_query_cache:
        try:
            del query_embs
            os.remove(query_cache_path)
        except OSError:
            pass

    logging.info(f"Saved exact retrieval results to {args.result_output}")


if __name__ == "__main__":
    main()

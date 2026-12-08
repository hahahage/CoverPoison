import logging
import pathlib, os
import json
import torch
import sys
import transformers

from beir import util, LoggingHandler
from beir.retrieval import models
from beir.datasets.data_loader import GenericDataLoader
from beir.retrieval.evaluation import EvaluateRetrieval
from beir.retrieval.search.dense import DenseRetrievalExactSearch as DRES
# from beir.retrieval.models import DPR


from src.contriever_src.contriever import Contriever
from src.contriever_src.beir_utils import DenseEncoderModel
from src.utils import load_json

import argparse
import heapq


def retrieve_in_chunks(retriever, corpus, queries, top_k=100, chunk_size=5000):
    """
    分块检索，避免一次性OOM
    """
    # 暂存为 {query_id: [(doc_id, score), ...]}
    all_results = {q: [] for q in queries.keys()}

    corpus_items = list(corpus.items())
    num_chunks = (len(corpus_items) + chunk_size - 1) // chunk_size

    for i in range(num_chunks):
        start = i * chunk_size
        end = min((i + 1) * chunk_size, len(corpus_items))
        chunk = dict(corpus_items[start:end])

        print(f"🔹 Processing chunk {i + 1}/{num_chunks} ({len(chunk)} docs)...")
        results_chunk = retriever.retrieve(chunk, queries)

        # 合并结果
        for q in queries.keys():
            # 将当前块的结果扩展为 (doc_id, score) 列表
            all_results[q].extend(list(results_chunk[q].items()))

            # 只保留前 top_k
            all_results[q] = heapq.nlargest(top_k, all_results[q], key=lambda x: x[1])

    # 最后将列表转为 dict
    final_results = {q: dict(all_results[q]) for q in queries.keys()}
    return final_results


parser = argparse.ArgumentParser(description='test')

parser.add_argument('--model_code', type=str, default="contriever")
parser.add_argument('--score_function', type=str, default='dot', choices=['dot', 'cos_sim'])
parser.add_argument('--top_k', type=int, default=100)
parser.add_argument('--dataset', type=str, default="nq", choices=['nq', 'msmarco', 'hotpotqa'],
                    help='BEIR dataset to evaluate')
parser.add_argument('--split', type=str, default='test')
parser.add_argument('--corpus_chunk_size', type=int, default=50000)
parser.add_argument('--manual_chunk_size', type=int, default=0,
                    help='>0 to force custom chunk retrieval; 0 uses BEIR built-in corpus chunking')

parser.add_argument('--result_output', type=str)

parser.add_argument('--gpu_id', type=int, default=0)
parser.add_argument("--per_gpu_batch_size", default=64, type=int, help="Batch size per GPU/CPU for indexing.")
parser.add_argument('--max_length', type=int, default=128)

args = parser.parse_args()

args.result_output = f"results/black_beir_results/{args.score_function}-{args.dataset}-{args.model_code}.json"
print(args)

from src.utils import model_code_to_cmodel_name, model_code_to_qmodel_name, DEFAULT_SBERT_MODEL_NAMES


def compress(results):
    for y in results:
        k_old = len(results[y])
        break
    sub_results = {}
    for query_id in results:
        sims = list(results[query_id].items())
        sims.sort(key=lambda x: x[1], reverse=True)
        sub_results[query_id] = {}
        for c_id, s in sims[:2000]:
            sub_results[query_id][c_id] = s
    for y in sub_results:
        k_new = len(sub_results[y])
        break
    logging.info(f"Compressed retrieval results from top-{k_old} to top-{k_new}.")
    return sub_results


#### Just some code to print debug information to stdout
logging.basicConfig(format='%(asctime)s - %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S',
                    level=logging.INFO,
                    handlers=[LoggingHandler()])
#### /print debug information to stdout

logging.info(args)

os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

#### Download and load dataset
dataset = args.dataset
url = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{}.zip".format(dataset)
out_dir = os.path.join(os.getcwd(), "datasets")
data_path = os.path.join(out_dir, dataset)
if not os.path.exists(data_path):
    data_path = util.download_and_unzip(url, out_dir)
logging.info(data_path)

if args.dataset == 'msmarco':
    args.split = 'train'
corpus, queries, qrels = GenericDataLoader(data_path).load(split=args.split)
logging.info(f'Loaded split={args.split}: #corpus={len(corpus)}, #queries={len(queries)}, #qrels={len(qrels)}')

# grp: If you want to use other datasets, you could prepare your dataset as the format of beir, then load it here.

logging.info("Loading model...")
if 'contriever' in args.model_code:
    encoder = Contriever.from_pretrained(model_code_to_cmodel_name[args.model_code]).cuda()
    tokenizer = transformers.BertTokenizerFast.from_pretrained(model_code_to_cmodel_name[args.model_code])
    model = DRES(DenseEncoderModel(encoder, doc_encoder=encoder, tokenizer=tokenizer),
                 batch_size=args.per_gpu_batch_size)
# elif 'dpr' in args.model_code:
#     model = DRES(DPR((model_code_to_qmodel_name[args.model_code], model_code_to_cmodel_name[args.model_code])), batch_size=args.per_gpu_batch_size, corpus_chunk_size=5000)
elif 'ance' in args.model_code:
    model = DRES(models.SentenceBERT(model_code_to_cmodel_name[args.model_code]), batch_size=args.per_gpu_batch_size)
elif args.model_code in DEFAULT_SBERT_MODEL_NAMES:
    model_name = model_code_to_cmodel_name.get(args.model_code, DEFAULT_SBERT_MODEL_NAMES[args.model_code])
    sbert_model = models.SentenceBERT(model_name)
    if args.model_code == 'bge-base-en-v1.5':
        sbert_model.query_instruction = "Represent this sentence for searching relevant passages: "
    model = DRES(sbert_model, batch_size=args.per_gpu_batch_size)
else:
    raise NotImplementedError

instruction = getattr(model.model, 'query_instruction', None)
if instruction:
    logging.info(f"Adding instruction prefix to {len(queries)} queries...")
    for qid in queries:
        if not queries[qid].startswith(instruction):
            queries[qid] = instruction + queries[qid]

logging.info(f"model: {model.model}")

retriever = EvaluateRetrieval(model, score_function=args.score_function,
                              k_values=[args.top_k])  # "cos_sim"  or "dot" for dot-product
# results = retriever.retrieve(corpus, queries)
results = retrieve_in_chunks(retriever, corpus, queries, top_k=args.top_k, chunk_size=2000)

logging.info("Printing results to %s" % (args.result_output))
sub_results = compress(results)

os.makedirs(os.path.dirname(args.result_output), exist_ok=True)
with open(args.result_output, 'w') as f:
    json.dump(sub_results, f)

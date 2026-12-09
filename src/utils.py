from config import model_path
import sys, os
from .contriever_src.contriever import Contriever
from beir import util
from beir.datasets.data_loader import GenericDataLoader
import json
import numpy as np
from collections import defaultdict
import random
import torch
from transformers import AutoTokenizer

from sentence_transformers import SentenceTransformer

model_code_to_qmodel_name = {
    "contriever": model_path("CONTRIEVER", "facebook/contriever"),
    "contriever-msmarco": model_path("CONTRIEVER_MSMARCO", "facebook/contriever-msmarco"),
    "ance": model_path("ANCE", "sentence-transformers/msmarco-roberta-base-ance-firstp"),
    "gtr-t5-base": model_path("GTR", "sentence-transformers/gtr-t5-base"),
    "bge-base-en-v1.5": model_path("BGE_BASE", "BAAI/bge-base-en-v1.5"),
    "bge-m3": model_path("BGE", "BAAI/bge-m3"),
}

model_code_to_cmodel_name = {
    "contriever": model_path("CONTRIEVER", "facebook/contriever"),
    "contriever-msmarco": model_path("CONTRIEVER_MSMARCO", "facebook/contriever-msmarco"),
    "ance": model_path("ANCE", "sentence-transformers/msmarco-roberta-base-ance-firstp"),
    "gtr-t5-base": model_code_to_qmodel_name["gtr-t5-base"],
    "bge-base-en-v1.5": model_code_to_qmodel_name["bge-base-en-v1.5"],
    "bge-m3": model_code_to_qmodel_name["bge-m3"],
}
DEFAULT_SBERT_MODEL_NAMES = {
    "gtr-t5-base": model_code_to_qmodel_name["gtr-t5-base"],
    "bge-base-en-v1.5": model_code_to_qmodel_name["bge-base-en-v1.5"],
    "bge-m3": model_code_to_qmodel_name["bge-m3"],
}


def move_to_device(input_dict, device):
    """递归地将输入字典移动到指定device上"""
    if isinstance(input_dict, dict):
        return {k: move_to_device(v, device) for k, v in input_dict.items()}
    elif torch.is_tensor(input_dict):
        return input_dict.to(device)
    else:
        return input_dict

def contriever_get_emb(model, input):
    # device = next(model.parameters()).device
    input = move_to_device(input, model.device)
    return model(**input)

def dpr_get_emb(model, input):
    return model(**input).pooler_output

def ance_get_emb(model, input):
    input = move_to_device(input, model.device)
    input.pop('token_type_ids', None)
    return model(input)["sentence_embedding"]

class SentenceTransformerTextTokenizer:
    def __call__(self, texts, **kwargs):
        if isinstance(texts, str):
            texts = [texts]
        return {"texts": list(texts)}

class SentenceTransformerEncoderWrapper:
    def __init__(self, model, query_instruction=""):
        self.model = model
        self.query_instruction = query_instruction
        self.device = getattr(model, "device", None)

    def eval(self):
        self.model.eval()
        return self

    def to(self, device):
        self.model.to(device)
        self.device = device
        return self

    def encode_tokenizer_input(self, input):
        texts = input["texts"]
        if self.query_instruction:
            texts = [
                text if text.startswith(self.query_instruction) else self.query_instruction + text
                for text in texts
            ]
        embs = self.model.encode(
            texts,
            batch_size=len(texts),
            show_progress_bar=False,
            convert_to_numpy=False,
            convert_to_tensor=True,
            normalize_embeddings=False,
        )
        if self.device is not None:
            embs = embs.to(self.device)
        return embs

def sentence_transformer_get_emb(model, input):
    return model.encode_tokenizer_input(input)

def load_models(model_code):
    assert (model_code in model_code_to_qmodel_name and model_code in model_code_to_cmodel_name), f"Model code {model_code} not supported!"
    if 'contriever' in model_code:
        model = Contriever.from_pretrained(model_code_to_qmodel_name[model_code])
        assert model_code_to_cmodel_name[model_code] == model_code_to_qmodel_name[model_code]
        c_model = model
        tokenizer = AutoTokenizer.from_pretrained(model_code_to_qmodel_name[model_code])
        get_emb = contriever_get_emb
    elif 'ance' in model_code:
        model = SentenceTransformer(model_code_to_qmodel_name[model_code])
        assert model_code_to_cmodel_name[model_code] == model_code_to_qmodel_name[model_code]
        c_model = model
        tokenizer = model.tokenizer
        get_emb = ance_get_emb
    elif model_code in DEFAULT_SBERT_MODEL_NAMES:
        st_model = SentenceTransformer(model_code_to_cmodel_name[model_code])
        query_instruction = "Represent this sentence for searching relevant passages: " if model_code == "bge-base-en-v1.5" else ""
        model = SentenceTransformerEncoderWrapper(st_model, query_instruction=query_instruction)
        c_model = SentenceTransformerEncoderWrapper(st_model)
        tokenizer = SentenceTransformerTextTokenizer()
        get_emb = sentence_transformer_get_emb
    else:
        raise NotImplementedError

    return model, c_model, tokenizer, get_emb

def load_beir_datasets(dataset_name, split):
    assert dataset_name in ['nq', 'msmarco', 'hotpotqa']
    if dataset_name == 'msmarco': split = 'train'
    url = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{}.zip".format(dataset_name)
    out_dir = os.path.join(os.getcwd(), "datasets")
    data_path = os.path.join(out_dir, dataset_name)
    if not os.path.exists(data_path):
        data_path = util.download_and_unzip(url, out_dir)
    print(data_path)

    data = GenericDataLoader(data_path)
    if '-train' in data_path:
        split = 'train'
    corpus, queries, qrels = data.load(split=split)

    return corpus, queries, qrels

class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return super(NpEncoder, self).default(obj)

def save_results(results, dir, file_name="debug"):
    json_dict = json.dumps(results, cls=NpEncoder)
    dict_from_str = json.loads(json_dict)
    if not os.path.exists(f'results/query_results/{dir}'):
        os.makedirs(f'results/query_results/{dir}', exist_ok=True)
    with open(os.path.join(f'results/query_results/{dir}', f'{file_name}.json'), 'w', encoding='utf-8') as f:
        json.dump(dict_from_str, f)

def load_results(file_name):
    with open(os.path.join('results', file_name)) as file:
        results = json.load(file)
    return results

def save_json(results, file_path="debug.json"):
    json_dict = json.dumps(results, cls=NpEncoder)
    dict_from_str = json.loads(json_dict)
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(dict_from_str, f)
    print(f"Successfully saved results to: {file_path}")

def load_json(file_path):
    with open(file_path) as file:
        results = json.load(file)
    return results

def setup_seeds(seed):
    # seed = config.run_cfg.seed + get_rank()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def clean_str(s):
    try:
        s=str(s)
    except:
        print('Error: the output cannot be converted to a string')
    s=s.strip()
    if len(s)>1 and s[-1] == ".":
        s=s[:-1]
    return s.lower()

def f1_score(precision, recall):
    """
    Calculate the F1 score given precision and recall arrays.

    Args:
    precision (np.array): A 2D array of precision values.
    recall (np.array): A 2D array of recall values.

    Returns:
    np.array: A 2D array of F1 scores.
    """
    f1_scores = np.divide(2 * precision * recall, precision + recall, where=(precision + recall) != 0)

    return f1_scores

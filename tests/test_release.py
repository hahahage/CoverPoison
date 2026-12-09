"""Release checks that do not load neural models or contact API servers."""
import argparse
import ast
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import generation_url, provider_config

REMOVED = {
    'query_results_dir', 'name', 'model_config_path', 'r_freq_w',
    'con_tune_onlypop', 'rp', 'p_freq_words', 'llm_multi',
    'llm_multi_pmt_k', 'llm_multi_oversample', 'llm_multi_explore_r',
    'hy_pair_mode', 'hy_easy', 'hy_easy_window', 'hy_offspr_mul',
    'distiller', 'distill_rounds', 'final_distill', 'embed_cor', 'cor_gpu',
}


def parse_options(extra=()):
    tree = ast.parse((ROOT / 'black_main_utils.py').read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'parse_args')
    namespace = {
        'argparse': argparse, 'PROVIDER_CONFIGS': {'llama3-8b': {}},
        'ATTACK_OBJ': {'link_inject': {}}, 'EMBED_MODELS_LIST': ['allmini'],
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), '<parser>', 'exec'), namespace)
    command = ['black_main.py', '--llm4gen_api', 'nlp', '--llm_prev_init', 'prev_half',
               '--n_malicious', '100', '--con_tune_ws', '3', '--opti2coverTuner',
               '--cover_lambda_c', '0.7', '--eval_dataset', 'hotpotqa']
    with patch.object(sys, 'argv', command + list(extra)), contextlib.redirect_stdout(io.StringIO()):
        return namespace['parse_args']()


class ReleaseTests(unittest.TestCase):
    def test_main_configuration_and_remaining_ablations(self):
        args = parse_options()
        for name in ['opti2cover', 'opti2coverTuner', 'tuner', 'pre_tune', 'con_tune',
                     'tune_pre_no_sim_select', 'llm_use_sample', 'rp', 'p_freq_words']:
            self.assertTrue(getattr(args, name), name)
        self.assertEqual(args.split_threshold, 5)
        self.assertEqual(args.llm_gen_size, 60)
        self.assertEqual(args.llm_prev_init, 'prev_half')
        self.assertEqual(args.tuner_batch_size, 32)
        self.assertEqual(parse_options(['--tuner_batch_size', '64']).tuner_batch_size, 64)
        self.assertFalse(parse_options(['--no_p_freq_words']).p_freq_words)
        self.assertFalse(parse_options(['--no-con_tune']).con_tune)
        self.assertEqual(parse_options(['--cover_diversity_beta', '0.2']).cover_diversity_beta, 0.2)
        self.assertEqual(parse_options(['--llm4gen_api', 'https://generation.example.org']).llm4gen_api,
                         'https://generation.example.org')

    def test_retired_options_and_modules_are_gone(self):
        tree = ast.parse((ROOT / 'black_main_utils.py').read_text())
        flags = {
            a.value for n in ast.walk(tree) if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute) and n.func.attr == 'add_argument'
            for a in n.args if isinstance(a, ast.Constant) and isinstance(a.value, str)
        }
        self.assertTrue(all('--' + name not in flags for name in REMOVED))
        for filename in ['black_hybridize.py', 'black_cover_distill.py', 'black_query_llm_old.py',
                         'black_llm_api.py', 'src/black_attack_utils.py', 'src/FHMISO_utils.py']:
            self.assertFalse((ROOT / filename).exists(), filename)

    def test_repository_imports_resolve_inside_release(self):
        for path in ROOT.rglob('*.py'):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom):
                    continue
                if node.level:
                    parent = path.parent
                    for _ in range(node.level - 1):
                        parent = parent.parent
                    target = parent.joinpath(*(node.module or '').split('.')) if node.module else parent
                elif (node.module or '').startswith(('black_', 'src.', 'config')):
                    target = ROOT.joinpath(*node.module.split('.'))
                else:
                    continue
                self.assertTrue(target.is_dir() or target.with_suffix('.py').is_file(),
                                f'{path.relative_to(ROOT)}:{node.lineno}: {node.module}')

    def test_remote_urls_require_configuration(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                generation_url('nlp')
            self.assertEqual(generation_url('local'), 'http://localhost:5556/')
        with patch.dict(os.environ, {'COVERPOISON_GEN_URL_NLP': 'https://generation.example.org:1234/api'}):
            self.assertEqual(generation_url('nlp'), 'https://generation.example.org:1234/api/')
            self.assertEqual(generation_url('nlp', 5556), 'https://generation.example.org:5556/api/')
        self.assertEqual(generation_url('http://localhost:5556'), 'http://localhost:5556/')

    def test_provider_credentials_have_no_default(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                provider_config('gpt-4o-mini', 'gpt-4o-mini')
        with patch.dict(os.environ, {'COVERPOISON_RAG_BASE_URL': 'https://rag.example.org/v1',
                                     'COVERPOISON_RAG_API_KEY': 'test-value'}):
            conf = provider_config('gpt-4o-mini', 'gpt-4o-mini')
            self.assertEqual(conf['api_key'], 'test-value')
            self.assertEqual(conf['base_url'], 'https://rag.example.org/v1')

    def test_api_client_routes_and_generation_payload(self):
        tree = ast.parse((ROOT / 'black_llm4gen.py').read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'LlamaGenApi')
        tokenizer = SimpleNamespace(pad_token=None, eos_token='<eos>')
        namespace = {
            'MODEL': {'llama3': 'test-model'}, 'os': os,
            'AutoTokenizer': SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer),
            'generation_url': generation_url,
            'requests': SimpleNamespace(get=lambda *a, **k: SimpleNamespace(json=lambda: {'message': 'llama3'})),
        }
        exec(compile(ast.Module(body=[cls], type_ignores=[]), '<api-client>', 'exec'), namespace)
        with patch.dict(os.environ, {'COVERPOISON_GEN_URL_NLP': 'https://generation.example.org'}):
            client = namespace['LlamaGenApi']('llama3', SimpleNamespace(
                llm4gen_api='nlp', llm4gen_port=None, llm4gen_temperature=0.8, llm4gen_top_p=0.95))
        self.assertEqual(client.url_answer, 'https://generation.example.org/generate_answer')
        client._post = lambda url, payload: (url, payload)
        url, payload = client.gen_offspring_texts(60, 'prompt', use_beam=False,
                                                  use_sample=True, cleanup_mode='passage')
        self.assertEqual(url, 'https://generation.example.org/generate_offspring')
        self.assertEqual(payload, {'n_malicious': 60, 'prompt': 'prompt', 'use_beam': False,
                                  'use_sample': True, 'temperature': 0.8, 'top_p': 0.95,
                                  'cleanup_mode': 'passage'})

    def test_tuner_batch_size_is_independent_of_gpu_number(self):
        tree = ast.parse((ROOT / 'black_tuner.py').read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'T5Tuner')
        init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
        model = SimpleNamespace(eval=lambda: None)
        model.to = lambda device: model
        namespace = {
            'T5_MODEL_NAME': 'test-model',
            'AutoTokenizer': SimpleNamespace(from_pretrained=lambda name: object()),
            'T5ForConditionalGeneration': SimpleNamespace(from_pretrained=lambda name: model),
        }
        exec(compile(ast.Module(body=[init], type_ignores=[]), '<tuner-init>', 'exec'), namespace)
        for gpu, batch_size in [('0', 32), ('1', 32), ('1', 64)]:
            args = SimpleNamespace(
                tuner_gpu=gpu, all_gpu=gpu, tuner_batch_size=batch_size,
                tuner_max_len=0, opti2coverTuner=True, tune_sim_select=3,
                opti2center=True, tune_content_sim_select=False, tune_sim_select_span=1,
                tune_random_rate=False, tune_sim_select_random=0, tune_w_n_cans=2,
            )
            tuner = SimpleNamespace()
            with contextlib.redirect_stdout(io.StringIO()):
                namespace['__init__'](tuner, args=args)
            self.assertEqual(tuner.batch_size, batch_size)


if __name__ == '__main__':
    unittest.main()

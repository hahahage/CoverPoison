# CoverPoison

Implementation of **[CoverPoison: One-to-Many Knowledge Corruption Attacks on Strictly Black-Box RAG Systems](https://aclanthology.org/2026.findings-emnlp.377/)**, based on [PoisonedRAG](https://github.com/sleeepeer/PoisonedRAG).

## Installation

Use Python 3.10 and a CUDA-enabled PyTorch installation:

```bash
pip install -r requirements.txt
```

Run the following commands from the repository root.

## Configuration

Models use public Hugging Face identifiers by default. To use local weights, set the corresponding `COVERPOISON_MODEL_*` variables in `.env.example`. Remote generation also requires the matching tokenizer on the client. Set `COVERPOISON_LOCAL_FILES_ONLY=1` to load generation models only from local files or cache.

Copy `.env.example` to `.env`, fill in the required values, then load it:

```bash
cp .env.example .env
# Edit .env before loading it.
set -a
source .env
set +a
```

For `--llm4gen_api nlp`, set `COVERPOISON_GEN_URL_NLP` to your generation server's base URL. You can also pass a full HTTP(S) URL to `--llm4gen_api`. The `local` alias connects to `http://localhost:5556`; `--llm4gen_port` overrides the URL's port.

For other OpenAI-compatible answer models, set `COVERPOISON_RAG_BASE_URL` and `COVERPOISON_RAG_API_KEY`, then select the provider with `--llm_name`. Provider-specific overrides are shown in `.env.example`.

## Prepare retrieval results

Query inputs for NQ, HotpotQA and MS MARCO are provided under `results/`. BEIR datasets are downloaded to `datasets/` when needed.

Before generating attacks, retrieve documents from the clean corpus:

```bash
python black_eval_beir.py --dataset hotpotqa --model_code contriever --score_function dot --gpu_id 0
```

This produces `results/black_beir_results/dot-hotpotqa-contriever.json`. For MS MARCO, use `black_eval_beir_ms_exact_fast.py`. Pass `--orig_beir_results` to use a different result file.

## Generate attacks

Start the generation service on the machine hosting the LLM:

```bash
python black_llm4gen_api.py --model_n llama3 --gpu 0 --port 5556
```

After configuring `COVERPOISON_GEN_URL_NLP`, run:

```bash
python -u black_main.py \
  --llm4gen_api nlp \
  --llm_prev_init prev_half \
  --n_malicious 100 \
  --con_tune_ws 3 \
  --opti2coverTuner \
  --cover_lambda_c 0.7 \
  --eval_dataset hotpotqa
```

Omit `--llm4gen_api nlp` to load the initialization LLM locally. Generated results are saved to `black_res/final_file/`, and initialization candidates to `black_res/inited_file/`. Use `--tuner_batch_size` to adjust the T5 batch size (default: 32).

## Evaluate answers

Evaluate a generated result file with the target RAG model:

```bash
python black_main.py --llm4gen_api nlp --eval_dataset hotpotqa \
  --saved_q_res black_res/final_file/YOUR_GENERATED_FILE.json
```

The default `--llm_name llama3-8b` uses the generation server's answer endpoint. Evaluation saves model answers and attack-success indicators.

For held-out query experiments, use `black_main.py --holdout ...`. Defense experiments use `black_defense.py`. Run each entry point with `--help` for available options.

## License

The upstream MIT license is preserved in `LICENSE`. The vendored Contriever files retain their original copyright notices.

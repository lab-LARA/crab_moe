# MoE Causal Reasoning (CRAB)

End-to-end research stack for **Mixture-of-Experts (MoE) augmented causal language models** on the **[CRAB](https://github.com/agromanou/CRAB)** pairwise causality benchmark: dataset preparation, training with optional LoRA, evaluation (regression + optional LLM-as-judge + counterfactual routing analysis), FastAPI backend, and a React web UI.

---

## Requirements

- **Python** ≥ 3.10  
- **PyTorch** with CUDA (recommended for training; CPU possible for small models, slow)  
- **Hugging Face** access for base model weights (e.g. [TinyLlama](https://huggingface.co/TinyLlama), [Phi-3](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct), [Mistral](https://huggingface.co/mistralai))  
- **Node.js** (optional) to build the web UI  
- **OpenAI-compatible API** (optional) for LLM-as-judge during evaluation

---

## Installation

Clone or copy this repository, then from the repository root:

```bash
python -m pip install -e .
```

This installs the `moe-crab` console script and the `moe_causal_reasoning` package.

Alternatively:

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

Verify:

```bash
python -m moe_causal_reasoning.cli --help
# or
moe-crab --help
```

---

## CRAB data

Download the official CRAB dataset from **[github.com/agromanou/CRAB](https://github.com/agromanou/CRAB)** (paper / Hugging Face links are listed there).

Convert raw CRAB JSON or JSONL into JSONL (one JSON object per line). Each line has: `documents` (article A + B), `event_1`, `event_2`, `gold_score`. Source letter classes (A/B/C) are **not** stored or used — supervision and evaluation use **score only**, including four-bin agreement (below 20, 20–49, 50–80, above 80).

**Single file** (backward compatible):

```bash
python -m moe_causal_reasoning.cli prepare path/to/crab.json path/to/crab_all.jsonl
```

**Train / validation / test split** (default 80% / 10% / 10%, stratified by **score bin**; falls back to a random shuffle if stratification is impossible):

```bash
python -m moe_causal_reasoning.cli prepare path/to/crab.json data/crab_splits --split \
  --train-ratio 0.8 --val-ratio 0.1 --test-ratio 0.1 --seed 42 --prefix crab
```

Writes `data/crab_splits/crab_train.jsonl`, `crab_val.jsonl`, `crab_test.jsonl`. Use `--no-stratify` for a single shuffled split without class balance. Override filenames with `--prefix`.

A small example is in `examples/crab_sample.json` and `outputs/crab_sample.jsonl` for smoke tests.

---

## Training

Basic training (default: **TinyLlama-1.1B**, MoE in the last 4 layers, 8 experts, top-2):

```bash
python -m moe_causal_reasoning.cli train \
  --dataset path/to/crab_train.jsonl \
  --output-dir outputs/runs/my_run \
  --base-model tinyllama
```

Use the `*_train.jsonl` file from a `--split` run for `--dataset`; reserve `*_val.jsonl` / `*_test.jsonl` for manual eval or future validation-loop support.

**Base model shortcuts** (see `moe_causal_reasoning/config.py`):

| Short name  | Hugging Face model ID |
|------------|------------------------|
| `tinyllama` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` |
| `phi3mini`  | `microsoft/Phi-3-mini-4k-instruct` |
| `mistral7b` | `mistralai/Mistral-7B-v0.1` |

You can pass any full **Hugging Face model id** as `--base-model`.

### Useful training flags

| Flag | Description |
|------|-------------|
| `--epochs` | Training epochs (float allowed) |
| `--batch-size` | Per-device batch size |
| `--grad-accum` | Gradient accumulation steps |
| `--lr` | Learning rate (default `2e-5`) |
| `--max-length` | Max sequence length for tokenization |
| `--moe-experts` | Number of experts per MoE layer |
| `--moe-top-k` | Top-k routing |
| `--moe-layers` | How many **upper** decoder layers use MoE FFN |
| `--load-balance` | Switch-style load-balancing loss coefficient |
| `--lm-weight` | Weight on LM / CE loss |
| `--mse-weight` | Weight on regression head (gold score 0–100) |

### LoRA (fewer trainable parameters on attention)

```bash
python -m moe_causal_reasoning.cli train \
  --dataset path/to/crab_train.jsonl \
  --output-dir outputs/runs/my_run_lora \
  --base-model tinyllama \
  --lora --lora-r 16 --lora-alpha 32 --lora-dropout 0.05
```

Optional explicit LoRA targets (otherwise inferred from the first attention block):

```bash
--lora-targets "q_proj,k_proj,v_proj,o_proj"
```

LoRA reduces trainable parameters mainly on **attention**; MoE expert FFNs remain dense and still contribute many parameters and optimizer states.

### Training outputs

Under `--output-dir` you typically get:

- `model.safetensors` — full model state (base + MoE [+ LoRA tensors])
- `crab_heads.pt` — regression/classification heads wrapped outside the HF model
- `moe_config.json` — MoE hyperparameters + `base_model_id`
- `lora_config.json` — present if `--lora` was used
- `run_manifest.json` — run summary (includes parameter counts when applicable)
- Tokenizer files saved alongside
- TensorBoard logs under the run directory (training uses `report_to=["tensorboard"]`)

---

## Evaluation

Greedy decoding and parsing `<Answer>N</Answer>`. Report includes:

- **Regression** (MSE, MAE, Pearson) on examples where a valid score was parsed (failed parses are excluded from regression counts).
- **Binned agreement**: gold vs predicted scores mapped to four bins — below 20, 20–49, 50–80, above 80 — with accuracy, macro-F1, and a confusion matrix (letter class from CRAB is not used).

```bash
python -m moe_causal_reasoning.cli eval \
  --checkpoint outputs/runs/my_run \
  --dataset path/to/crab_eval.jsonl \
  --max-samples 100
```

### LLM-as-judge (reasoning quality)

Uses an OpenAI-compatible **chat completions** API. Set on the machine running eval:

```bash
set MOE_JUDGE_API_KEY=sk-...           # Windows PowerShell: $env:MOE_JUDGE_API_KEY="..."
set MOE_JUDGE_BASE_URL=https://api.openai.com/v1   # optional
set MOE_JUDGE_MODEL=gpt-4o-mini                   # optional
```

```bash
python -m moe_causal_reasoning.cli eval \
  --checkpoint outputs/runs/my_run \
  --dataset path/to/crab_eval.jsonl \
  --max-samples 50 \
  --llm-judge --judge-max-samples 20
```

Optional overrides: `--judge-model`, `--judge-base-url`, `--judge-api-key`.

### Counterfactual routing deltas

Compares MoE expert routing on the **factual** prompt vs a **counterfactual** prompt (Event 1 and Event 2 swapped). Reports per-layer Jensen–Shannon divergence and related statistics.

```bash
python -m moe_causal_reasoning.cli eval \
  --checkpoint outputs/runs/my_run \
  --dataset path/to/crab_eval.jsonl \
  --max-samples 32 \
  --counterfactual-routing --counterfactual-max-samples 24
```

You can combine `--llm-judge` and `--counterfactual-routing` (higher latency and API cost).

---

## Web API and UI

### Start the FastAPI server

```bash
python -m moe_causal_reasoning.cli serve --host 127.0.0.1 --port 8000
```

Or:

```bash
moe-crab serve
```

### Environment variables

| Variable | Purpose |
|----------|---------|
| `MOE_CRAB_OUTPUTS` | Root for `outputs/` (default: `./outputs` relative to process cwd) |
| `MOE_CRAB_FRONTEND_DIST` | Path to built frontend `dist/` to mount the UI at `/ui` |
| `MOE_JUDGE_*` | See evaluation section (judge on server when using extended eval) |

### HTTP endpoints (overview)

- `GET /api/health` — health check  
- `GET /api/runs` — list training run folders under the outputs root  
- `POST /api/train` — launch a training subprocess (body: dataset path, model, MoE settings, optional LoRA)  
- `GET /api/train/{job_id}` — subprocess job status  
- `POST /api/inference` — generate text + optional routing heatmap payload  
- `POST /api/eval/extended` — regression + optional judge + optional counterfactual routing  
- `GET /api/runs/{run_id}/metrics` — TensorBoard scalar summaries when available  

### Build the React UI

```bash
cd frontend
npm install
npm run build
```

Serve the API with the static UI (example paths—adjust for your machine):

**Windows PowerShell:**

```powershell
$env:MOE_CRAB_FRONTEND_DIST = "C:\path\to\moe_causalreasoning\frontend\dist"
python -m moe_causal_reasoning.cli serve
```

Open **`http://127.0.0.1:8000/ui/`** — the Vite dev server proxies `/api` when you run `npm run dev` from `frontend/`.

---

## Command reference (`moe-crab`)

```text
prepare   <input.json> <output.jsonl | dir> [--split … train/val/test ratios]
train     --dataset … --output-dir … [training & MoE & LoRA flags]
eval      --checkpoint … --dataset … [--llm-judge …] [--counterfactual-routing …]
serve     [--host …] [--port …] [--app module:app]
```

---

## Project layout (high level)

```text
moe_causal_reasoning/    # Python package
  backend/               # FastAPI app
  data/                  # CRAB prompts, JSONL prep, dataset
  eval/                  # Metrics, LLM judge, counterfactual routing
  inference/             # Generation + routing, checkpoint loading
  models/                # MoE FFN + injection
  training/              # Trainer, LoRA helpers, run_training
  cli.py
frontend/                # Vite + React UI
examples/                  # Sample CRAB JSON
moe_causal_reasoning_prd.md   # Product / research requirements
outputs/                   # Default artifact location (created at runtime)
```

---

## Troubleshooting

- **CUDA OOM**: Reduce `--moe-experts`, `--moe-layers`, `--batch-size`, use `tinyllama`, enable `--lora`, or shorten `--max-length`. MoE runs all experts each forward step (research-friendly implementation).  
- **Judge errors**: Confirm `MOE_JUDGE_API_KEY` and network access to `MOE_JUDGE_BASE_URL`.  
- **Checkpoint load fails**: Ensure `moe_config.json`, `model.safetensors`, and tokenizer files exist under the run directory; LoRA runs also need `lora_config.json`.  

---

## Citation

CRAB benchmark:

```bibtex
@inproceedings{romanou2023crab,
  title={CRAB: Assessing the Strength of Causal Relationships Between Real-world Events},
  author={Romanou, Angelika and Montariol, Syrielle and Paul, Debjit and Laugier, Leo and Aberer, Karl and Bosselut, Antoine},
  year={2023},
  booktitle={EMNLP},
  eprint={2311.04284},
  archivePrefix={arXiv},
  primaryClass={cs.CL}
}
```

Repository: [https://github.com/agromanou/CRAB](https://github.com/agromanou/CRAB)

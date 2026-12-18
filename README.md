# Looking Ahead

**Can language models predict how fine-tuning will change them?**

CS599 B1 (Advanced NLP), Boston University. Ethan Cappelleri and Jay Patel.

We show a model a small batch of training examples and ask: "If you were fine-tuned on these, would your answer to this question change?" We then fine-tune a copy with a few LoRA steps and check whether the model was right. The key comparison is **self-prediction vs. cross-prediction**: if a model predicts its own changes better than another model can, that is evidence of self-knowledge rather than general knowledge of how fine-tuning works. We also compare self-prediction with outside signals (topic similarity, the model's own loss, and batch type) for Qwen3.5 0.8B, 4B, 9B and 27B.

Model weights and results are not in this repo. Section 3 explains how to download the data and models, and Section 5 how to reproduce the results.

---

## 1. Directory layout

The code lives in this repo. Models, caches, and results live **outside** it, in a working folder (`$LA`), because they are too large (or too private) for GitHub.

### This repository

```
looking-ahead/
├── README.md
├── .gitignore          also excludes model weights (*.safetensors, *.pt, *.bin) and logs
├── src/                shared code: data building, prompts, LoRA updates, metrics
├── scripts/            files we run directly (see Section 5)
│   └── check_qwen.py   setup check: model loads, thinking is off, P("Yes") readable, LoRA step runs
├── jobs/               batch job scripts for BU's SCC (edit the project name and paths for your cluster)
│   └── check.sh        runs check_qwen.py as a batch job
├── data/processed_v2/  question and batch files (the first 100 records are the report's data)
├── configs/            settings for each experiment run
└── notebooks/          analysis and plots for the reports
```

### Working folder (`$LA`)

```
/path/to/lookahead/     <- $LA
├── env.sh        settings loaded every session (source env.sh)
├── repo/         this repository
├── hf_cache/     Hugging Face token and dataset cache (private: chmod 700)
├── cache/        pip, torch, and Triton caches (kept out of your home directory)
├── results/      experiment outputs (not in git)
├── logs/         batch job logs
└── models/       model weights, downloaded from Hugging Face (Section 3, step 6)
```

**Download the models yourself** from Hugging Face into your own `$MODELS` folder (Section 3, step 6).

| Model | Folder in `$MODELS` | Used for |
| --- | --- | --- |
| Qwen3.5 0.8B, 4B, 9B | `Qwen3.5-0.8B`, `Qwen3.5-4B`, `Qwen3.5-9B` | all experiments |
| Qwen3.5 27B | `Qwen3.5-27B` | all experiments (about 55 GB) |
| Llama 3.1 8B Instruct | `Llama-3.1-8B-Instruct` | cross-prediction only (gated) |

---

## 2. Dependencies and why we use them

Conda environment `lookahead`, Python 3.12. Versions verified working on an L40S node on Nov 6, 2026: **torch 2.11.0+cu128, transformers 5.22.2, peft 0.21.2**.

| Package | Why we need it |
| --- | --- |
| `torch` (CUDA 12.8 build) | runs the models on the GPU. We use the cu128 build, not plain `pip install torch` (which is built for CUDA 13), so it works on any machine whose driver supports CUDA 12.8 or newer. |
| `transformers` (>= 5.2) | loads Qwen3.5 and Llama, applies chat templates, and gives us next-token probabilities. 5.2.0 is the first version that includes Qwen3.5. |
| `peft` | LoRA: the small, cheap fine-tuning update we apply to each copy of the model. |
| `accelerate` | needed by transformers to place models on the GPU (`device_map="cuda"`). |
| `datasets` | downloads and caches CounterFact. |
| `huggingface_hub` | the `hf` command for logging in and downloading models. |
| `sentence-transformers` | embeddings for the topic-similarity baseline (how similar a batch is to a question). |
| `scikit-learn`, `scipy` | AUROC, Spearman correlation, and the bootstrap. |
| `pandas` | results tables. |
| `matplotlib` | figures. |

**Optional, not installed:** `flash-linear-attention` and `causal-conv1d`. They speed up Qwen3.5's linear-attention layers. Without them, transformers prints a warning and uses a slower but correct PyTorch fallback. All our results were produced without them.

**Dataset:** `azhx/counterfact` (CounterFact, Meng et al. 2022; 19,728 train / 2,191 test) for true/false fact pairs used to build the questions and the targeted, related and unrelated batches.

---

## 3. Setup

**1. Folders** (pick a folder with about 150 GB free, and use its path in place of `/path/to`)

```bash
mkdir -p /path/to/lookahead/{hf_cache,cache,results,logs,models}
cd /path/to/lookahead
```

**2. Settings file** (paste the whole block)

```bash
cat > env.sh << 'EOF'
export LA=/path/to/lookahead
export HF_HOME=$LA/hf_cache
export XDG_CACHE_HOME=$LA/cache
export TRITON_CACHE_DIR=$LA/cache/triton
export MODELS=$LA/models
EOF
source env.sh
echo $HF_HOME
```

The last line should print `/path/to/lookahead/hf_cache`.

**3. Conda configuration** (BU's SCC only; pick your project when asked)

```bash
module load miniconda
setup_scc_condarc.sh
```

**4. Python environment** (on a GPU node)

Request a GPU node (the command below is for BU's SCC; on your own GPU machine, skip it):

```bash
qrsh -P <your project> -l gpus=1 -l gpu_c=8.0 -pe omp 4 -l h_rt=02:00:00
```

Once the prompt shows a node name, run:

```bash
module load miniconda
cd /path/to/lookahead && source env.sh
conda create -n lookahead python=3.12 -y
conda activate lookahead
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install "transformers>=5.2" peft accelerate datasets huggingface_hub \
    sentence-transformers scikit-learn scipy pandas matplotlib
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The last line should print a version ending in `+cu128`, followed by `True`. Stay in this session for steps 5–7.

**5. Hugging Face login** (Llama 3.1 is gated, so request access on its Hugging Face page first)

```bash
hf auth login
```

**6. Dataset and models**

```bash
python -c "from datasets import load_dataset; load_dataset('azhx/counterfact'); print('dataset ok')"
```

Download the models into `$MODELS` (about 100 GB in total; the 27B model alone is about 55 GB):

```bash
for m in Qwen/Qwen3.5-0.8B Qwen/Qwen3.5-4B Qwen/Qwen3.5-9B Qwen/Qwen3.5-27B meta-llama/Llama-3.1-8B-Instruct; do
  hf download $m --local-dir $MODELS/${m#*/}
done
```

**7. Clone the repo and run the setup check**

```bash
cd $LA
git clone https://github.com/tenjx10/looking-ahead.git repo
ls $MODELS
cd repo && python scripts/check_qwen.py
```

The check should end with `All checks passed.`

## 4. Every session

### Where to run things

- **Login node** lets do the file editing, git, light commands, and submitting jobs here.
- **GPU node**: anything that loads a model or trains.

### Setup commands

On the login node:

```bash
module load miniconda
conda activate lookahead
source /path/to/lookahead/env.sh
cd $LA/repo
git pull
```

For an interactive GPU session, request a node first, then run the same setup lines (except git pull):

```bash
qrsh -P <your project> -l gpus=1 -l gpu_c=8.0 -pe omp 4 -l h_rt=02:00:00
```

---

## 5. Reproducing the results

Run from the repo root (`cd $LA/repo`). Outputs go to `$LA/results`.

```bash
# 1. Questions and batches
python -m scripts.build_cf_probes
python -m scripts.build_batches --n-probes 100

# 2. Choose the update setting on questions 0-29 (Tables 1 and 8); repeat for each setting
python -m scripts.run_updates --model Qwen3.5-0.8B --lr 3e-4 --steps 30 --limit 30 --tag pilot
python -m scripts.pilot_table --model Qwen3.5-0.8B

# 3. Main runs on questions 30-99 (tag main for 0.8B/4B, main70 for 9B/27B)
python -m scripts.run_updates --model Qwen3.5-4B --lr 3e-4 --steps 30 --start 30 --limit 70 --tag main

# 4. Analysis (Tables 2, 4, 7, 9 and 10)
python -m scripts.analyze_updates   --results lora_updates_Qwen3.5-4B_lr0.0003_steps30_main.jsonl
python -m scripts.analyze_direction --results lora_updates_Qwen3.5-4B_lr0.0003_steps30_main.jsonl
python -m scripts.within_and_paired

# 5. Figures 1-4
python -m scripts.paper_figures

# 6. Prompt wording (Table 5)
python -m scripts.run_prompts --model Qwen3.5-4B --start 30 --limit 70 --tag main
python -m scripts.analyze_prompts --results lora_updates_Qwen3.5-4B_lr0.0003_steps30_main.jsonl \
    --prompts prompts_Qwen3.5-4B_main.jsonl

# 7. Cross-prediction (Table 6 and Figure 5)
python -m scripts.run_cross_prediction --help
python -m scripts.analyze_cross_prediction --help
python -m scripts.cross_plot
```

Steps 3, 4 and 6 are shown for the 4B model; repeat them for the other sizes. Confidence intervals are 95% bootstrap intervals over questions (2,000 resamples, seed 0). Self-predictions are read in float32; running on a different GPU type can shift AUROC by about .01–.02.

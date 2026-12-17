# Looking Ahead

**Can language models predict how fine-tuning will change them?**

CS599 B1 (Advanced NLP), Boston University. Ethan Cappelleri and Jay Patel.

We show a model a small batch of training examples and ask: "If you were fine-tuned on these, would your answer to this question change?" We then fine-tune a copy with a few LoRA steps and check whether the model was right. The key comparison is **self-prediction vs. cross-prediction**: if a model predicts its own changes better than another model can, that is evidence of self-knowledge rather than general knowledge of how fine-tuning works.

---

## 1. Directory layout

The code lives in this repo. Models, caches, and results live **outside** it, in project space on the SCC, because they are too large (or too private) for GitHub.

### This repository

```
looking-ahead/
├── README.md
├── .gitignore          also excludes model weights (*.safetensors, *.pt, *.bin) and logs
├── src/                shared code: data building, prompts, LoRA updates, metrics
├── scripts/            files we run directly
│   └── check_qwen.py   setup check: model loads, thinking is off, P("Yes") readable, LoRA step runs
├── jobs/               SCC batch job scripts
│   └── check.sh        runs check_qwen.py as a batch job
├── configs/            settings for each experiment run
└── notebooks/          analysis and plots for the reports
```

### On the SCC (one per person)

```
/projectnb/cs599b1/students/<BU username>/lookahead/     ← $LA
├── env.sh        settings loaded every session (source env.sh)
├── repo/         this repository
├── hf_cache/     Hugging Face token and dataset cache (private: chmod 700)
├── cache/        pip, torch, and Triton caches (kept out of the 10 GB home directory)
├── results/      experiment outputs (not in git)
├── logs/         batch job logs
└── models/       model weights; ONLY in Jay's folder
```

**Models are stored once**, at `/projectnb/cs599b1/students/patelnj/lookahead/models`. `$MODELS` points there for both of us.

| Model | Folder in `$MODELS` | Status |
| --- | --- | --- |
| Qwen3.5 0.8B | `Qwen3.5-0.8B` | Downloaded and verified |
| Qwen3.5 2B, 4B, 9B | `Qwen3.5-2B`, `Qwen3.5-4B`, `Qwen3.5-9B` | Download when needed |
| Llama 3.1 8B Instruct | `Llama-3.1-8B-Instruct` | Download before cross-prediction (gated) |
| Qwen3.5 27B | `Qwen3.5-27B` | Download last (about 55 GB) |

---

## 2. Dependencies and why we use them

Conda environment `lookahead`, Python 3.12. Versions verified working on an L40S node on Nov 6, 2026: **torch 2.11.0+cu128, transformers 5.22.2, peft 0.21.2**.

| Package | Why we need it |
| --- | --- |
| `torch` (CUDA 12.8 build) | runs the models on the GPU. We use the cu128 build, not plain `pip install torch` (which is built for CUDA 13), so it works on any SCC node whose driver supports CUDA 12.8 or newer. |
| `transformers` (≥ 5.2) | loads Qwen3.5 and Llama, applies chat templates, and gives us next-token probabilities. 5.2.0 is the first version that includes Qwen3.5. |
| `peft` | LoRA: the small, cheap fine-tuning update we apply to each copy of the model. |
| `accelerate` | needed by transformers to place models on the GPU (`device_map="cuda"`). |
| `datasets` | downloads and caches MMLU and CounterFact. |
| `huggingface_hub` | the `hf` command for logging in and downloading models. |
| `sentence-transformers` | embeddings for the topic-similarity baseline (how similar a batch is to a question). |
| `scikit-learn` | AUROC, accuracy, calibration, and the logistic-regression baseline. |
| `pandas` | results tables. |
| `bitsandbytes` | 4-bit loading, in case the 27B model needs QLoRA to fit in memory. |

**Optional, not installed:** `flash-linear-attention` and `causal-conv1d`. They speed up Qwen3.5's linear-attention layers. Without them, transformers prints a warning and uses a slower but correct PyTorch fallback. Install them only if training turns out to be too slow.

**Datasets:** `cais/mmlu` (config `all`) for multiple-choice probe questions, and `azhx/counterfact` (CounterFact, Meng et al. 2022; 19,728 train / 2,191 test) for true/false fact pairs used to build targeted and related batches.

---

## 3. Setup


create a Hugging Face **Read** token (huggingface.co → Settings → Access Tokens), and request access to `meta-llama/Llama-3.1-8B-Instruct` on its Hugging Face page.

**1. Folders** (login node)

```bash
cd /projectnb/cs599b1/students/$USER
mkdir -p lookahead/{hf_cache,cache,results,logs}
cd lookahead
```

**2. Settings file** (paste the whole block)

```bash
cat > env.sh << 'EOF'
export LA=/projectnb/cs599b1/students/$USER/lookahead
export HF_HOME=$LA/hf_cache
export XDG_CACHE_HOME=$LA/cache
export TRITON_CACHE_DIR=$LA/cache/triton
export MODELS=/projectnb/cs599b1/students/patelnj/lookahead/models
EOF
source env.sh
echo $HF_HOME
```

The last line should print `/projectnb/cs599b1/students/<your username>/lookahead/hf_cache`.

**3. Conda configuration** (pick `cs599b1` when asked)

```bash
module load miniconda
setup_scc_condarc.sh
```

**4. Python environment** (on a GPU node)

Request a GPU node:

```bash
qrsh -P cs599b1 -l gpus=1 -l gpu_c=8.0 -pe omp 4 -l h_rt=02:00:00
```

Once the prompt shows a node name, run:

```bash
module load miniconda
cd /projectnb/cs599b1/students/$USER/lookahead && source env.sh
conda create -n lookahead python=3.12 -y
conda activate lookahead
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install "transformers>=5.2" peft accelerate datasets huggingface_hub \
    sentence-transformers scikit-learn pandas bitsandbytes
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The last line should print a version ending in `+cu128`, followed by `True`. Stay in this session for steps 5–7.

**5. Hugging Face login** (choose "Paste an access token", and answer `n` to the git credential question)

```bash
chmod 700 $HF_HOME
hf auth login
hf auth whoami
```

**6. Datasets**

```bash
python -c "from datasets import load_dataset; load_dataset('cais/mmlu', 'all'); load_dataset('azhx/counterfact'); print('datasets ok')"
```

**7. GitHub and the setup check**

Note: you may need to create an SSH key

```bash
ssh-keygen -t ed25519 -C "your-email@bu.edu"
cat ~/.ssh/id_ed25519.pub
ssh -T git@github.com
```

Clone the repo

```bash
cd $LA
git clone git@github.com:tenjx10/looking-ahead.git repo
git config --global user.name "Your Name"
git config --global user.email "your-email@bu.edu"
ls $MODELS
cd repo && python scripts/check_qwen.py
```

The check should end with All checks passed.
---

## 4. Every session

### Where to run things

- **Login node** lets do the file editing, git, light commands, and submitting jobs here.
- **GPU node**: anything that loads a model or trains. You can't log in to a GPU node directly, so request one with qrsh.

### Setup commands

On the login node:

```bash
module load miniconda
conda activate lookahead
source /projectnb/cs599b1/students/$USER/lookahead/env.sh
cd $LA/repo
git pull
```

For an interactive GPU session, request a node first, then run the same setup lines (except git pull):

```bash
qrsh -P cs599b1 -l gpus=1 -l gpu_c=8.0 -pe omp 4 -l h_rt=02:00:00
```

### Things for us to keep in mind

- never commit model weights, caches, or results. Write outputs to `$LA/results`.
- always run `source env.sh`. Otherwise downloads go to the wrong place, and your 10 GB home directory fills up.
- don't run `chmod g-...` on `models/`; it can cancel the ACL access. Use `setfacl` instead (I learned this the hard way).
- leave GPU sessions with `exit` when you're done.

---
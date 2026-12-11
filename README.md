# FMLR: Fused Multi-Latent Reasoning

<p align="center">
  <a href="https://arxiv.org/abs/2612.07173"><img src="https://img.shields.io/badge/Paper-arXiv%3A2612.07173-B31B1B?logo=arxiv&logoColor=white" alt="arXiv Paper"></a>
  <a href="https://huggingface.co/tinnel123/FMLR-8B"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-FMLR--8B-blue" alt="HuggingFace Model"></a>
  <a href="https://huggingface.co/datasets/tinnel123/FMLR-Dataset"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-FMLR--Dataset-amber" alt="HuggingFace Dataset"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-slate" alt="License"></a>
</p>

Official PyTorch implementation, model weights, and full training corpora for ***Fused Multi-Latent Reasoning: Unified Multimodal Reasoning in Latent Space (FMLR)*** — a two-stage multimodal latent reasoning framework that compresses interleaved region-grounded visual-textual chains of thought into **compact, adaptive continuous latent trajectories**.

<p align="center">
  <img src="assets/teaser.png" width="96%" alt="FMLR Paradigm Overview">
</p>

---

## Highlights

- **Fused Visual-Semantic Latent Space**: Instead of generating verbose `<box>...</box><think>...</think>` token chains or reconstructing low-level pixel patches, FMLR aligns each continuous latent unit with a unified 4,096-D multimodal embedding fusing both the **cropped region of interest** and its **stepwise semantic rationale**.
- **Minimum-Sufficient Latent GRPO (`MSL-GRPO`)**: Jointly optimizes continuous Gaussian latent actions, calibrated binary `<latent>` / `</latent_end>` stopping decisions ($b_{\mathrm{cont}} = 3.82$ for $k < 3$), and discrete `<answer>` tokens using counterfactual prefix sufficiency probing (`S`), task correctness (`C`), per-unit latent cost (`L`), and false-abstention calibration.
- **Strong Accuracy–Efficiency Pareto Frontier**: Built on `Qwen3-VL-8B-Instruct`, the released standalone **FMLR-8B** checkpoint ([`tinnel123/FMLR-8B`](https://huggingface.co/tinnel123/FMLR-8B)) reaches **73.86%** macro-average accuracy across 8 visual reasoning benchmarks (`13,266` questions total; **73.85%** strict rule-only without LLM judge — **+6.07 pp** over `Qwen3-VL-8B-Instruct` `67.79%`, **+5.95 pp** over `Qwen3-VL-8B-Thinking` `67.90%`, and **+2.32 pp** over Stage-1 alignment `71.53%`) with a benchmark-macro average of **2.33** latent steps (`2.22` question-pooled) and **9.5** output tokens (`122×` fewer than Thinking macro; `9.85` vs. `1,010.4` / `103×` fewer question-pooled), delivering a **12.9×** inference speedup over explicit thinking VLMs (`1.714s` vs. `22.088s` per query under matched 4MP same-hardware evaluation).

---

## Method & Data Pipeline

### 1. Two-Stage Training Framework

<p align="center">
  <img src="assets/pipeline.png" width="96%" alt="Two-Stage FMLR Training Pipeline">
</p>

1. **Stage 1 — Fused-Latent Alignment (`fmlr/train_stage1.py`)**: Performs on-policy autoregressive latent unrolling ($1 \le N_i \le 6$, ViT patch encoder frozen, full 8B language backbone + LM head + vision–language merger trained), supervising emitted hidden states against 4,096-D `Qwen3-VL-Embedding-8B` fused step targets ($\lambda_{\mathrm{align}} = 0.15$, $\lambda_{\mathrm{cos}} = 0.25$) while calibrating the binary `<latent>` / `</latent_end>` stopping boundary ($\lambda_{\mathrm{stop}} = 0.15$) and final `<answer>` cross-entropy, consolidated across complementary multi-domain, high-resolution, and presence-calibrated experts via subspace interpolation (`fmlr/model_soup.py`).
2. **Stage 2 — Minimum-Sufficient Latent GRPO (`fmlr/train_stage2_msl_grpo.py`)**: Samples groups of $G$ hybrid trajectories per prompt (rank-64 LoRA, $\alpha = 128$, language projections + vision–language merger), probes each latent prefix $k \in \{1, \dots, O_i\}$ ($B = 8$) to locate the earliest sufficient step $k_i^*$ where gold-answer confidence crosses $\tau = 0.70$, and optimizes Eq. (5):
   $$R_i = C_i \bigl(1 + \lambda_{\mathrm{suf}} S_i\bigr) - \lambda_{\mathrm{len}} \frac{O_i - 1}{B} - \gamma_{\mathrm{abs}} E_i$$
   (e.g., for $B = 8, \lambda_{\mathrm{suf}} = 0.30, \lambda_{\mathrm{len}} = 0.05, E_i = 0$, a correct rollout with $k_i^* = 2$ scores **1.29375** when stopping at $O_i = 2$ vs. **1.20625** at $O_i = 4$), anchored to the frozen Stage-1 reference policy via dimension-normalized Gaussian, Bernoulli, and categorical KL regularization ($\sigma = 0.35$, $\beta = 0.04$, $\gamma_{\mathrm{abs}} = 0.40$, and within-group Best-of-$G$ positive-trajectory anchor $\lambda_{\mathrm{pos}} = 0.12$ on $\mathcal{L}_{\mathrm{ans}} + 0.25\,\mathcal{L}_{\mathrm{stop}}$), followed by LoRA checkpoint soup consolidation (`fmlr/model_soup.py`).

### 2. Bidirectional-Verified Dataset Construction

<p align="center">
  <img src="assets/data_pipeline.png" width="90%" alt="FMLR Dataset Construction and Bidirectional Verification">
</p>

---

## Main Results & Empirical Analysis

> **Aggregation Convention**: Across all tables below (matching the paper), `Macro` accuracy, `Mean K`, and `Tok` report the **equal-weight macro-average across benchmarks** (`fmlr/scoring.py` reports both `macro_*` and question-weighted `micro_*` metrics side by side and enforces 13,266-item completeness by default).

### 1. Comparison Across 8 Vision-Centric Benchmarks (Table 1, 13,266 Questions)

| Model | MMVP | HR-4K | HR-8K | AI2D | MME-RW | V\* | TextVQA | VisPuz |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Closed-source Frontier Models* | | | | | | | | |
| GPT-4o | 72.0 | 59.0 | 55.5 | 84.6 | 52.0 | 67.5 | 77.4 | 41.3 |
| Gemini-2.0-Flash | — | — | — | — | — | — | — | 45.0 |
| Gemini-2.5-Pro (Thinking) | — | 87.3 | 85.4 | 90.9 | — | 83.8 | — | 60.9 |
| GPT-5 high | — | — | — | 89.7 | — | 72.8 | — | 57.3 |
| GPT-5 mini high | — | 78.6 | 74.4 | 88.2 | — | 78.6 | — | 59.3 |
| Claude 3.5 Sonnet | 45.5 | — | — | 81.2 | 51.6 | — | 74.1 | 42.4 |
| *Open-source Base VLMs (`Qwen3-VL-8B`)* | | | | | | | | |
| Qwen3-VL-8B (Thinking, 8K budget) | 79.3 | 69.3 | 66.5 | 84.2 | 46.7 | 81.7 | 78.6 | **36.9** |
| Qwen3-VL-8B (Instruct) | 78.7 | 76.8 | 69.5 | 82.3 | 49.2 | 82.7 | 83.5 | 19.7 |
| *Explicit Visual Tool-Use Models* | | | | | | | | |
| PixelReasoner | 67.0 | 72.9 | 66.9 | — | 49.7 | 80.1 | — | — |
| DeepEyes | — | 75.1 | 72.6 | 37.0 | 53.2 | 83.3 | 40.4 | — |
| DeepEyesV2 | — | 77.9 | 73.8 | — | **64.9** | 81.8 | — | — |
| *Latent Reasoning Methods* | | | | | | | | |
| LVR-7B | 71.7 | 70.8 | 63.0 | 77.3 | 50.6 | 81.7 | 75.1 | 29.4 |
| Monet-7B | — | 71.0 | 68.0 | — | 55.5 | 83.3 | — | 35.0 |
| CapImagine | — | 74.1 | 70.7 | — | 54.8 | **85.9** | — | — |
| LVR-8B (Controlled 10k+2.4k, Table 5) | 78.3 | 75.0 | 70.8 | 84.7 | 51.2 | 82.2 | 80.8 | 34.4 |
| Monet-8B (Controlled 10k+2.4k, Table 5) | 78.3 | 74.6 | 70.3 | 84.7 | 52.2 | 81.2 | 80.2 | 33.9 |
| **FMLR-8B (Ours, Full)** | **85.3** | **79.1** | **75.8** | **86.6** | 58.2 | 85.3 | **83.7** | 36.8 |
| *$\Delta$ vs. Qwen3-VL-8B (Instruct, unrounded)* | *+6.7* | *+2.4* | *+6.3* | *+4.3* | *+9.0* | *+2.6* | *+0.2* | *+17.1* |

### 2. Supervision, Latent Representation & Optimization Ablation (Table 2)

| Setting | MMVP | HR-4K | HR-8K | AI2D | MME-RW | V\* | TextVQA | VisPuz | **Macro** | **Mean $K$** | **Tok** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3-VL-8B-Instruct | 78.67 | 76.75 | 69.50 | 82.25 | 49.19 | 82.72 | 83.53 | 19.69 | 67.79 | — | 265.0 |
| Qwen3-VL-8B-Thinking (8K budget) | 79.33 | 69.25 | 66.50 | 84.20 | 46.74 | 81.68 | 78.63 | 36.90 | 67.90 | — | 1,165.3 |
| + Visual CoT SFT (4K budget) | 77.67 | 78.12 | 69.38 | 82.93 | 48.57 | **85.86** | 83.52 | 31.16 | 69.65 | — | 364.7 |
| + Auto-CoT (4K budget) | 78.33 | 73.88 | 67.12 | 83.68 | 48.15 | 83.77 | 86.72 | 36.82 | 69.81 | — | 404.0 |
| + Refine CoT (4K budget) | 77.67 | 75.38 | 69.50 | 83.81 | 49.71 | 83.77 | **87.08** | 37.41 | 70.54 | — | 403.7 |
| + Visual CoT SFT + ZebraCoT SFT | 74.67 | 77.00 | 70.38 | 83.03 | 52.79 | 82.72 | 79.23 | 34.85 | 69.33 | — | 188.7 |
| + Refine CoT SFT + ZebraCoT SFT | 73.33 | 74.38 | 69.25 | 82.74 | 53.88 | 79.58 | 78.95 | 34.25 | 68.29 | — | 172.5 |
| + Refine CoT SFT + ZebraCoT GRPO | 77.33 | 77.38 | 69.00 | 84.42 | 51.17 | 82.20 | 86.74 | **40.41** | 71.08 | — | 373.5 |
| Non-latent CoT + GRPO | 79.33 | 75.50 | 69.12 | 85.23 | 50.55 | 83.25 | 86.44 | 39.13 | 71.07 | — | 438.0 |
| + Separate Latent (SFT, 10k matched) | 66.67 | 72.25 | 66.38 | 83.06 | 44.82 | 80.10 | 67.12 | 34.76 | 64.39 | 5.27 | 33.9 |
| + Separate Latent + MSL-GRPO (10k+2.4k) | 78.00 | 73.62 | 69.50 | 84.84 | 48.31 | 80.63 | 74.93 | 36.56 | 68.30 | 1.04 | 10.7 |
| + Fused Latent (SFT, 10k matched) | 77.33 | 75.00 | 69.50 | 84.78 | 49.71 | 79.58 | 78.24 | 34.76 | 68.61 | 2.79 | 12.9 |
| + Fused Latent (SFT, Stage-1) | 79.00 | 77.62 | 74.62 | 84.10 | 53.31 | 85.34 | 82.83 | 35.45 | 71.53 | 1.00 | 8.7 |
| + Fused Latent + GRPO ($R = C$) | 83.00 | 78.50 | 75.38 | 86.40 | **58.62** | 85.34 | 83.84 | 36.64 | 73.47 | 2.30 | 9.6 |
| **FMLR-8B (Fused Latent + MSL-GRPO)** | **85.33** | **79.12** | **75.75** | **86.59** | 58.21 | 85.34 | 83.69 | 36.82 | **73.86** | **2.33** | **9.5** |

### 3. Stage-2 Reward Component Ablation (Table 3)

| Reward Variant | MMVP | HR-4K | HR-8K | AI2D | MME-RW | V\* | TextVQA | VisPuz | **Macro** | **Mean $K$** | **Tok** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stage-1 SFT (Fused Latent) | 79.00 | 77.62 | 74.62 | 84.10 | 53.31 | 85.34 | 82.83 | 35.45 | 71.53 | 1.00 | 8.7 |
| + Stage-2 GRPO ($C$ only, 50 steps) | 83.00 | 78.50 | 75.38 | 86.40 | 58.62 | 85.34 | **83.84** | 36.64 | 73.47 | 2.30 | 9.6 |
| + Stage-2 GRPO ($C + L$, 50 steps) | 83.33 | 78.38 | 75.38 | 86.08 | 58.68 | **85.86** | 83.73 | 36.47 | 73.49 | 1.00 | 8.3 |
| + Stage-2 GRPO ($C + S$, 50 steps) | 83.67 | 78.62 | 75.38 | 85.72 | **59.20** | **85.86** | 83.55 | **37.16** | 73.64 | 1.01 | 8.4 |
| **FMLR-8B (`Full`: $C + S + L$)** | **85.33** | **79.12** | **75.75** | **86.59** | 58.21 | 85.34 | 83.69 | 36.82 | **73.86** | **2.33** | **9.5** |

### 4. Same-Hardware Accuracy, Tokens & Synchronized Latency (Table 4 & Table 15, 2,091 Questions, 4MP, `batch=1`)

| Model | Gen. Cap | Macro4 (%) | Full Seq. Tok (Macro4 / Pooled) | Sampled Ans. Tok (Pooled) | Mean / Med. / P95 Latency (s) | Mean $K$ (Macro4 / Pooled) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3-VL-8B (Instruct) | 4,096 | 75.94 | 160.84 / 224.54 | 222.58 | 8.031 / 3.801 / 13.863 | — |
| Qwen3-VL-8B (Thinking) | 8,192 | 74.06 | 515.78 / 672.69 | 94.43 | 22.088 / 8.183 / 68.234 | — |
| + Visual CoT SFT | 4,096 | 76.43 | 82.23 / 121.03 | 116.88 | 5.000 / 2.047 / 9.213 | — |
| + Refine CoT SFT | 4,096 | 76.44 | 142.71 / 202.72 | 200.86 | 7.436 / 2.302 / 9.928 | — |
| LVR-7B | 1,024 | 72.07 | 21.68 / 22.22 | 3.15 | 2.712 / 2.869 / 3.631 | 8.00 / 8.00 |
| **FMLR-8B (Ours)** | 64 | **79.14** | **9.22 / 9.35** | **3.02** | **1.714 / 1.772 / 2.465** | **2.18 / 2.33** |

<p align="center">
  <img src="assets/efficiency_stopping.png" width="49%" alt="Accuracy-Latency Frontier and Stopping Schedule">
  <img src="assets/reward_adaptive_k.png" width="49%" alt="Stage-2 Reward Ablation and Adaptive Latent Depth">
</p>

<p align="center">
  <img src="assets/finegrained_paradigms.png" width="90%" alt="Fine-Grained Category Gains and Controlled 8B Latent Paradigms">
</p>

---

## Released Resources on HuggingFace

| Resource | HuggingFace Repository | Description |
| :--- | :--- | :--- |
| **Model (`Full`)** | [`tinnel123/FMLR-8B`](https://huggingface.co/tinnel123/FMLR-8B) | Standalone `Qwen3-VL-8B` checkpoint reproducing **73.86%** Macro8 under `EVAL_PRESET=main_highres` (`safetensors`, 4 shards, `16.35 GiB`) |
| **Datasets (All Tiers)** | [`tinnel123/FMLR-Dataset`](https://huggingface.co/datasets/tinnel123/FMLR-Dataset) | Full `FMLR-400K-SFT` (`404,055` traces), full `FMLR-510K-EMB` (`521,043` fused trajectories: `403,593` VisCoT + `117,450` Zebra-CoT), decontaminated training split (`70,365` S1 + `20,588` S2; `67,596` unique sample IDs across `S1 ∪ S2`), and all image archives (`152.40 GiB`) |

---

## Installation

```bash
git clone https://github.com/tinnel123666888/FMLR.git
cd FMLR
pip install -r requirements.txt
```

---

## Quickstart: Single-Image Adaptive Inference

`fmlr.demo_infer` automatically downloads [`tinnel123/FMLR-8B`](https://huggingface.co/tinnel123/FMLR-8B) from HuggingFace Hub (or loads a local directory) and performs adaptive continuous latent reasoning ($K \in [1, 8]$, calibrated $b_{\mathrm{cont}} = 3.82$):

```bash
python -m fmlr.demo_infer \
  --model-path tinnel123/FMLR-8B \
  --image assets/teaser.png \
  --question "What are the three reasoning paradigms compared in this figure?"
```

Or in Python:

```python
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from fmlr.latent_policy import LatentActor, LatentPolicyConfig

model_id = "tinnel123/FMLR-8B"
device = "cuda:0"

processor = AutoProcessor.from_pretrained(model_id, min_pixels=2408448, max_pixels=16777216)
tokenizer = processor.tokenizer
model = AutoModelForImageTextToText.from_pretrained(
    model_id, dtype=torch.bfloat16, attn_implementation="sdpa"
).to(device).eval()

cfg = LatentPolicyConfig(
    latent_start_id=tokenizer.encode("<latent_start>", add_special_tokens=False)[0],
    latent_token_id=tokenizer.encode("<latent>", add_special_tokens=False)[0],
    latent_end_id=tokenizer.encode("</latent_end>", add_special_tokens=False)[0],
    eos_token_id=tokenizer.eos_token_id,
    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    answer_prefix_ids=tuple(tokenizer.encode("\n<answer>", add_special_tokens=False)),
    sigma=0.35,
    min_latent_steps=1,
    max_latent_steps=8,
    max_answer_tokens=64,
    continue_logit_bias=3.82,
)
actor = LatentActor(model, cfg)

image = Image.open("your_image.jpg").convert("RGB")
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Solve this visual problem."}]},
]
prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v
          for k, v in processor(text=[prompt], images=[image], return_tensors="pt").items()}

traj = actor.rollout(inputs, num_generations=1, deterministic=True)[0]
print("Latent steps K =", traj.latent_steps)
print("Output:", "\n<answer>" + tokenizer.decode(traj.answer_ids, skip_special_tokens=True))
```

---

## Downloading & Unpacking the Full Datasets

Download [`tinnel123/FMLR-Dataset`](https://huggingface.co/datasets/tinnel123/FMLR-Dataset) into `./datasets_raw` and extract into `./datasets` from the repository root:

```bash
huggingface-cli download tinnel123/FMLR-Dataset --repo-type dataset --local-dir ./datasets_raw

# Unpack annotations and curated extra images -> ./datasets/
tar -xzf ./datasets_raw/FMLR_400K_SFT_annotations.tar.gz
tar -xzf ./datasets_raw/FMLR_510K_EMB_annotations.tar.gz
tar -xf  ./datasets_raw/FMLR_Curated_Train_bundle.tar

# Unpack VisCoT (9 shards) and Zebra-CoT (18 shards) source images -> ./datasets/images/
for f in ./datasets_raw/viscot_images/FMLR_viscot_*.tar ./datasets_raw/zebracot_images/FMLR_zebracot_*.tar; do
  tar -xf "$f"
done
```

After extraction, `./datasets` has the unified relative structure expected by all training scripts (`--image-root ./datasets`):

```text
datasets/
├── FMLR-400K-SFT/
│   └── fmlr_400k_sft.jsonl              # 404,055 explicit SFT traces (403,595 with numeric <box> step pairs + 460 explanatory)
├── FMLR-510K-EMB/                       # 521,043 total 4096-D fused-latent trajectories:
│   ├── fmlr_510k_emb_viscot.jsonl       #   403,593 serialized VisCoT trajectories (from the 403,595 boxed traces, minus 2 unserialized records)
│   └── fmlr_510k_emb_zebracot.jsonl     #   117,450 Zebra-CoT trajectories
├── FMLR-Curated-Train/
│   ├── stage1_train_70k.jsonl           # 70,365 Stage-1 rows (13.50% of 521,043; 57,500 unique IDs)
│   └── stage2_msl_grpo_20k.jsonl        # 20,588 Stage-2 RL prompts (3.95% of 521,043; 11,960 canonical base IDs after stripping s2_; 67,596 canonical IDs in S1 ∪ S2 = 12.97%)
└── images/
    ├── viscot/cot/                      # Visual-CoT images
    ├── zebracot/                        # Zebra-CoT images
    └── curated_extra/                   # 33,994 high-resolution & domain-curated images
```

---

## Reproducing Training & Evaluation

### 1. (Optional) Encode Custom Fused-Latent Targets from Explicit Traces

```bash
python -m fmlr.encode_fused_embeddings \
  --input ./datasets/FMLR-400K-SFT/fmlr_400k_sft.jsonl \
  --image-root ./datasets \
  --output ./outputs/custom_fused_4096.jsonl \
  --embedding-model Qwen/Qwen3-VL-Embedding-8B
```

### 2. Stage-1: Fused-Latent Alignment & Subspace Consolidation

Initializes `<latent_start>`, `<latent>`, and `</latent_end>` on `Qwen/Qwen3-VL-8B-Instruct` and runs distributed Stage-1 alignment ($N_i \le 6$, frozen ViT + full LLM + merger):

```bash
NPROC_PER_NODE=8 DATA_ROOT=./datasets OUTPUT_DIR=./outputs/fmlr_8b_stage1 \
  bash scripts/run_stage1.sh
```

To consolidate complementary domain/resolution Stage-1 alignment experts via subspace interpolation (Table 14):

```bash
python -m fmlr.model_soup \
  --parents ./outputs/s1_arm_c ./outputs/s1_arm_b ./outputs/s1_arm_a \
  --weights 0.55 0.30 0.15 \
  --visual-weights 0.40 0.50 0.10 \
  --head-weights 0.55 0.25 0.20 \
  --preserve-special-from 151665 \
  --out ./outputs/fmlr_8b_stage1_soup
```

### 3. Stage-2: Minimum-Sufficient Latent GRPO (`MSL-GRPO`) & LoRA Consolidation

Trains the rank-64 LoRA hybrid Gaussian–Bernoulli–categorical policy (`--lora-merger`, $b_{\mathrm{cont}} = 3.82$, Eq. 5 reward + Best-of-$G$ anchor $\lambda_{\mathrm{pos}} = 0.12$) on `./datasets/FMLR-Curated-Train/stage2_msl_grpo_20k.jsonl`:

```bash
NPROC_PER_NODE=8 \
STAGE1_MODEL=./outputs/fmlr_8b_stage1_soup \
DATA_ROOT=./datasets \
OUTPUT_DIR=./outputs/fmlr_8b_stage2_msl_grpo \
  bash scripts/run_stage2_msl_grpo.sh
```

To merge multi-stage LoRA adapters onto a consolidated Stage-2 base checkpoint (`fmlr/model_soup.py`):

```bash
python -m fmlr.model_soup \
  --base ./outputs/fmlr_8b_stage2_msl_grpo/merged \
  --lora-adapters ./outputs/fmlr_8b_stage2_highres/checkpoint-16/adapter \
  --lora-weights 0.48 \
  --out ./outputs/fmlr_8b_full
```

### 4. Multi-GPU Evaluation Across the 8 Benchmarks

Prepare `<benchmark>.jsonl` manifests (`mmvp`, `hrbench_4k`, `hrbench_8k`, `ai2d`, `mme_realworld_lite`, `vstar`, `textvqa`, `visualpuzzles`) in `./benchmarks`.

- **Main High-Resolution Protocol (Tables 1–3, `--eval-preset main_highres`, default — reproduces `73.85%` strict rule-only Macro8 [`83.61%` official 10-annotator TextVQA] and `73.86%` Macro8 [`83.69%` TextVQA] with semantic-judge fallback on `tinnel123/FMLR-8B`)**: `[2,408,448, 16,777,216]` pixels, $b_{\mathrm{cont}} = 3.82$, and uncertainty-gated hybrid local crop re-verification ($p_{\max} < 0.93$, weight `0.48` on closed-set; $p_{\max} < 0.97$, weight `0.50`, or initial abstention prediction on five-choice):

```bash
NPROC_PER_NODE=8 \
MODEL_PATH=tinnel123/FMLR-8B \
MANIFEST_DIR=./benchmarks \
IMAGE_ROOT=./benchmarks \
EVAL_PRESET=main_highres \
OUTPUT_DIR=./outputs/eval_fmlr_8b_highres \
  bash scripts/run_eval.sh
```

- **Same-Hardware 2,091-Item Timing Protocol (Tables 4 & 15, `--eval-preset paired_4mp` on the 4 high-resolution perception subsets)**: `[100,352, 4,014,080]` pixels, $b_{\mathrm{cont}} = 3.82$, no local crop zoom, device-synchronized per-item timers:

```bash
NPROC_PER_NODE=8 \
MODEL_PATH=tinnel123/FMLR-8B \
MANIFEST_DIR=./benchmarks \
IMAGE_ROOT=./benchmarks \
EVAL_PRESET=paired_4mp \
DATASETS=mmvp,hrbench_4k,hrbench_8k,vstar \
OUTPUT_DIR=./outputs/eval_fmlr_8b_timing_2091 \
  bash scripts/run_eval.sh
```

- **Full 8-Benchmark Matched 4MP Stopping Control Protocol (Table 10, `13,266` items)**: omit `DATASETS` with `EVAL_PRESET=paired_4mp`.
- **Paper Dual-Protocol Semantic Judge (`--judge-*`)**: Deterministic canonical letter/string matching and the official MMF 10-annotator TextVQA soft-accuracy evaluator run first (`73.85%` strict rule-only Macro8, `83.61%` TextVQA); when `--judge-api-base` / `--judge-model` is provided (add `--judge-textvqa` in `fmlr.scoring` to include zero-credit TextVQA surface phrasings, or `--verdicts-jsonl` to replay archived per-item verdicts), zero-credit free-form responses that are not a wrong bare option letter fall back to an OpenAI-compatible semantic judge (`73.86%` Macro8 across 18 total judge calls, including 4 TextVQA upgrades to `83.69%`):

```bash
torchrun --nproc_per_node=8 -m fmlr.evaluate \
  --model-path tinnel123/FMLR-8B \
  --manifest-dir ./benchmarks \
  --image-root ./benchmarks \
  --output-dir ./outputs/eval_fmlr_8b_highres \
  --eval-preset main_highres \
  --judge-api-base "http://localhost:8000/v1" \
  --judge-api-key "${OPENAI_API_KEY}" \
  --judge-model "Qwen/Qwen3.5-397B-A17B"
```

---

## Repository Structure

```text
FMLR/
├── assets/                          # Paper figures & empirical charts
├── configs/
│   └── stage1_train.json            # Stage-1 dataset configuration
├── fmlr/
│   ├── demo_infer.py                # Single-image adaptive latent inference demo
│   ├── device_utils.py              # CUDA / NPU / MLU distributed helpers
│   ├── latent_policy.py             # LatentActor, calibrated stopping, prefix probing & replay
│   ├── init_special_tokens.py       # Special token initialization on base VLM
│   ├── encode_fused_embeddings.py   # 4096-D fused crop+rationale target encoder
│   ├── filter_nonflat_prompts.py    # Pass@G non-flat difficulty filter for Stage-2 RL
│   ├── train_stage1.py              # Stage-1 Fused-Latent Alignment trainer
│   ├── train_stage2_msl_grpo.py     # Stage-2 MSL-GRPO trainer (Eq. 5 + Best-of-G anchor)
│   ├── model_soup.py                # Subspace weight interpolation & LoRA soup merger
│   ├── evaluate.py                  # Multi-GPU evaluator (main_highres & paired_4mp presets)
│   ├── scoring.py                   # Official MMF TextVQA, MCQ & strict completeness scorecard
│   └── vendor/
│       └── textvqa_official.py      # Official BSD-3-Clause MMF EvalAI TextVQA evaluator
└── scripts/
    ├── run_stage1.sh
    ├── run_stage2_msl_grpo.sh
    └── run_eval.sh
```

---

## License

This project is released under the [Apache 2.0 License](LICENSE).

---

## Citation

If you find FMLR useful for your research, please consider citing our paper:

```bibtex
@misc{xu2026fusedmultilatentreasoningunified,
      title={Fused Multi-Latent Reasoning: Unified Multimodal Reasoning in Latent Space}, 
      author={Tianrun Xu and Qixun Wang and Yue Sun and Yuan Wang and Fengyun Rao and Jing Lyu and Yifan Sun and Jing Liu and Feng Chen},
      year={2026},
      eprint={2612.07173},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.07173}, 
}
```

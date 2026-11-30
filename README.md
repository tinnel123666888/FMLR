# FMLR: Fused Multimodal Latent Reasoning

<p align="center">
  <a href="https://huggingface.co/tinnel123/FMLR-8B"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-FMLR--8B-blue" alt="HuggingFace Model"></a>
  <a href="https://huggingface.co/datasets/tinnel123/FMLR-Dataset"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-FMLR--Dataset-amber" alt="HuggingFace Dataset"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-slate" alt="License"></a>
</p>

Official PyTorch implementation, model weights, and full training corpora for **FMLR (Fused Multimodal Latent Reasoning)** — a two-stage multimodal latent reasoning framework that compresses interleaved region-grounded visual-textual chains of thought into **compact, adaptive continuous latent trajectories**.

<p align="center">
  <img src="assets/teaser.png" width="96%" alt="FMLR Paradigm Overview">
</p>

---

## Highlights

- **Fused Visual-Semantic Latent Space**: Instead of generating verbose `<box>...</box><think>...</think>` token chains or reconstructing low-level pixel patches, FMLR aligns each continuous latent step with a unified 4,096-D multimodal embedding fusing both the **cropped region of interest** and its **stepwise semantic rationale**.
- **Minimum Sufficient Latent GRPO (`MSL-GRPO`)**: Jointly optimizes continuous Gaussian latent actions, binary `<latent>` / `</latent_end>` stopping decisions, and discrete `<answer>` tokens using counterfactual prefix sufficiency probing (`S`), task correctness (`C`), and over-thinking regularization (`L`).
- **Strong Accuracy–Efficiency Pareto Frontier**: Built on `Qwen3-VL-8B-Instruct`, **FMLR-8B** reaches **73.95%** macro-average accuracy across 8 visual reasoning benchmarks (**+4.01%** over the base model and **+2.42%** over Stage-1 alignment) with an average of **1.74** latent steps and **8.96** generated tokens, delivering a **6.2×** inference speedup over explicit thinking VLMs.

---

## Method & Data Pipeline

### 1. Two-Stage Training Framework

<p align="center">
  <img src="assets/pipeline.png" width="96%" alt="Two-Stage FMLR Training Pipeline">
</p>

1. **Stage 1 — Fused-Latent Alignment (`fmlr/train_stage1.py`)**: Performs on-policy autoregressive latent unrolling, supervising emitted hidden states against 4,096-D `Qwen3-VL-Embedding-8B` fused step targets while calibrating the binary `<latent>` / `</latent_end>` stopping boundary and final `<answer>` cross-entropy.
2. **Stage 2 — Minimum Sufficient Latent GRPO (`fmlr/train_stage2_msl_grpo.py`)**: Samples groups of $G = 8$ hybrid trajectories per prompt, probes each prefix $m \in \{1, \dots, K_i\}$ to locate the earliest sufficient latent step $k^*$ where gold-answer confidence exceeds $\tau = 0.70$, and optimizes:
   $$R_i = C_i \bigl(1 + \lambda_{\mathrm{suf}} S_i\bigr) - \lambda_{\mathrm{len}} \frac{O_i}{B}$$
   anchored to the frozen Stage-1 reference policy via exact Gaussian, Bernoulli, and categorical KL regularization.

### 2. Bidirectional-Verified Dataset Construction

<p align="center">
  <img src="assets/data_pipeline.png" width="90%" alt="FMLR Dataset Construction and Bidirectional Verification">
</p>

---

## Main Results & Empirical Analysis

| Model | Backbone | MMVP | HR-4K | HR-8K | AI2D | MME-RW | V\* | TextVQA | VisPuz | **Avg.** | **Mean $K$** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base Instruct | Qwen3-VL-8B-Instruct | 76.7 | 74.8 | 70.6 | 83.2 | 52.8 | 82.2 | 82.9 | 36.3 | 69.94 | — |
| Visual CoT SFT | Qwen3-VL-8B-Instruct | 78.0 | 76.9 | 71.1 | 82.8 | 54.1 | 83.2 | 82.1 | 36.7 | 70.61 | — |
| Refine CoT SFT | Qwen3-VL-8B-Instruct | 78.7 | 77.2 | 71.5 | 83.1 | 54.6 | 83.8 | 82.4 | 37.0 | 71.04 | — |
| **FMLR-8B (Stage 1)** | Qwen3-VL-8B-Instruct | 79.3 | 77.6 | 72.4 | 81.9 | 56.8 | 84.3 | 81.2 | 38.7 | 71.53 | 1.00 |
| **FMLR-8B (Full, Ours)** | Qwen3-VL-8B-Instruct | **81.7** | **80.0** | **74.1** | **84.6** | **60.2** | **85.9** | **83.2** | **41.9** | **73.95** | **1.74** |

<p align="center">
  <img src="assets/efficiency_stopping.png" width="49%" alt="Accuracy-Latency Frontier and Stopping Schedule">
  <img src="assets/reward_adaptive_k.png" width="49%" alt="Stage-2 Reward Ablation and Adaptive Latent Depth">
</p>

<p align="center">
  <img src="assets/finegrained_paradigms.png" width="90%" alt="Fine-Grained Category Gains and Matched 8B Latent Paradigms">
</p>

---

## Released Resources on HuggingFace

| Resource | HuggingFace Repository | Description |
| :--- | :--- | :--- |
| **Model (`Full`)** | [`tinnel123/FMLR-8B`](https://huggingface.co/tinnel123/FMLR-8B) | Standalone `Qwen3-VL-8B` checkpoint after Stage-1 Fused-Latent Alignment + Stage-2 `MSL-GRPO` (`safetensors`, 4 shards) |
| **Datasets (All Tiers)** | [`tinnel123/FMLR-Dataset`](https://huggingface.co/datasets/tinnel123/FMLR-Dataset) | Full `FMLR-400K-SFT` (`404,055`), full `FMLR-510K-EMB` (`521,043`), decontaminated training split (`70,365` S1 + `20,588` S2), and all `VisCoT` / `Zebra-CoT` / `curated_extra` image archives |

---

## Installation

```bash
git clone https://github.com/tinnel123666888/FMLR.git
cd FMLR
pip install -r requirements.txt
```

---

## Quickstart: Single-Image Adaptive Inference

`fmlr.demo_infer` automatically downloads [`tinnel123/FMLR-8B`](https://huggingface.co/tinnel123/FMLR-8B) from HuggingFace Hub (or loads a local directory) and performs adaptive continuous latent reasoning ($K \in [1, 8]$):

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

processor = AutoProcessor.from_pretrained(model_id)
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
    min_latent_steps=1,
    max_latent_steps=8,
    max_answer_tokens=64,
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
│   └── fmlr_400k_sft.jsonl              # 404,055 explicit <box>...</box><think>...</think> SFT traces
├── FMLR-510K-EMB/
│   ├── fmlr_510k_emb_viscot.jsonl       # 403,593 VisCoT 4096-D fused-latent trajectories
│   └── fmlr_510k_emb_zebracot.jsonl     # 117,450 Zebra-CoT 4096-D fused-latent trajectories
├── FMLR-Curated-Train/
│   ├── stage1_train_70k.jsonl           # 70,365 decontaminated Stage-1 training samples
│   └── stage2_msl_grpo_20k.jsonl        # 20,588 non-flat Stage-2 MSL-GRPO prompts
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

### 2. Stage-1: Fused-Latent Alignment

Initializes `<latent_start>`, `<latent>`, and `</latent_end>` on `Qwen/Qwen3-VL-8B-Instruct` and runs distributed Stage-1 alignment:

```bash
NPROC_PER_NODE=8 DATA_ROOT=./datasets OUTPUT_DIR=./outputs/fmlr_8b_stage1 \
  bash scripts/run_stage1.sh
```

### 3. Stage-2: Minimum Sufficient Latent GRPO (`MSL-GRPO`)

Trains the hybrid Gaussian–Bernoulli–categorical policy on top of the Stage-1 checkpoint and exports a standalone merged HuggingFace checkpoint (`--save-merged`):

```bash
NPROC_PER_NODE=8 \
STAGE1_MODEL=./outputs/fmlr_8b_stage1/checkpoint-500 \
DATA_ROOT=./datasets \
OUTPUT_DIR=./outputs/fmlr_8b_stage2_msl_grpo \
  bash scripts/run_stage2_msl_grpo.sh
```

### 4. Multi-GPU Evaluation Across the 8 Benchmarks

Prepare `<benchmark>.jsonl` manifests (`mmvp`, `hrbench_4k`, `hrbench_8k`, `ai2d`, `mme_realworld_lite`, `vstar`, `textvqa`, `visualpuzzles`) in `./benchmarks` and run:

```bash
NPROC_PER_NODE=8 \
MODEL_PATH=tinnel123/FMLR-8B \
MANIFEST_DIR=./benchmarks \
IMAGE_ROOT=./benchmarks \
OUTPUT_DIR=./outputs/eval_fmlr_8b \
  bash scripts/run_eval.sh
```

To enable an optional OpenAI-compatible LLM judge for semantic answer equivalence on free-form responses:

```bash
torchrun --nproc_per_node=8 -m fmlr.evaluate \
  --model-path tinnel123/FMLR-8B \
  --manifest-dir ./benchmarks \
  --image-root ./benchmarks \
  --output-dir ./outputs/eval_fmlr_8b \
  --judge-api-base "https://api.openai.com/v1" \
  --judge-api-key "${OPENAI_API_KEY}" \
  --judge-model "gpt-4o-mini"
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
│   ├── latent_policy.py             # LatentActor, Gaussian rollout, prefix probing & replay
│   ├── init_special_tokens.py       # Special token initialization on base VLM
│   ├── encode_fused_embeddings.py   # 4096-D fused crop+rationale target encoder
│   ├── filter_nonflat_prompts.py    # Pass@G non-flat difficulty filter for Stage-2 RL
│   ├── train_stage1.py              # Stage-1 Fused-Latent Alignment trainer
│   ├── train_stage2_msl_grpo.py     # Stage-2 MSL-GRPO trainer
│   ├── evaluate.py                  # Multi-GPU adaptive benchmark evaluator & pass@G screener
│   ├── scoring.py                   # Official MMF TextVQA, MMVP, MCQ & open-ended scorer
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

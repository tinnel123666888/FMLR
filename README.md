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
- **Minimum-Sufficient Latent GRPO (`MSL-GRPO`)**: Jointly optimizes continuous Gaussian latent actions, binary `<latent>` / `</latent_end>` stopping decisions, and discrete `<answer>` tokens using counterfactual prefix sufficiency probing (`S`), task correctness (`C`), and per-unit latent cost (`L`).
- **Strong Accuracy–Efficiency Pareto Frontier**: Built on `Qwen3-VL-8B-Instruct`, **FMLR-8B** reaches **73.95%** macro-average accuracy across 8 visual reasoning benchmarks (`13,266` questions total — **+6.16%** over `Qwen3-VL-8B-Instruct` `67.79%` and **+2.42%** over Stage-1 alignment `71.53%`) with an average of **1.74** latent steps and **9.0** output tokens, delivering a **6.2×** inference speedup over explicit thinking VLMs (`1.634s` vs. `10.168s` per query).

---

## Method & Data Pipeline

### 1. Two-Stage Training Framework

<p align="center">
  <img src="assets/pipeline.png" width="96%" alt="Two-Stage FMLR Training Pipeline">
</p>

1. **Stage 1 — Fused-Latent Alignment (`fmlr/train_stage1.py`)**: Performs on-policy autoregressive latent unrolling, supervising emitted hidden states against 4,096-D `Qwen3-VL-Embedding-8B` fused step targets while calibrating the binary `<latent>` / `</latent_end>` stopping boundary and final `<answer>` cross-entropy.
2. **Stage 2 — Minimum-Sufficient Latent GRPO (`fmlr/train_stage2_msl_grpo.py`)**: Samples groups of $G$ hybrid trajectories per prompt, probes each latent prefix $k \in \{1, \dots, O_i\}$ ($B = 8$) to locate the earliest sufficient step $k^*$ where gold-answer confidence exceeds $\tau = 0.70$, and optimizes:
   $$R_i = C_i \bigl(1 + \lambda_{\mathrm{suf}} S_i\bigr) - \lambda_{\mathrm{len}} \frac{O_i}{B}$$
   anchored to the frozen Stage-1 reference policy via exact Gaussian, Bernoulli, and categorical KL regularization ($\sigma = 0.5$, $\lambda_{\mathrm{suf}} = 0.3$, $\lambda_{\mathrm{len}} = 0.1$, $\beta = 0.01$).

### 2. Bidirectional-Verified Dataset Construction

<p align="center">
  <img src="assets/data_pipeline.png" width="90%" alt="FMLR Dataset Construction and Bidirectional Verification">
</p>

---

## Main Results & Empirical Analysis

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
| Qwen3-VL-8B (Thinking) | 76.7 | 65.8 | 64.3 | 73.9 | 44.1 | 79.1 | 78.1 | 11.1 |
| Qwen3-VL-8B (Instruct) | 78.7 | 76.8 | 69.5 | 82.3 | 49.2 | 82.7 | 83.5 | 19.7 |
| *Explicit Visual Tool-Use Models* | | | | | | | | |
| PixelReasoner | 67.0 | 72.9 | 66.9 | — | 49.7 | 80.1 | — | — |
| DeepEyes | — | 75.1 | 72.6 | 37.0 | 53.2 | 83.3 | 40.4 | — |
| DeepEyesV2 | — | 77.9 | 73.8 | — | **64.9** | 81.8 | — | — |
| *Latent Reasoning Methods* | | | | | | | | |
| LVR-7B | 71.7 | 70.8 | 63.0 | 77.3 | 50.6 | 81.7 | 75.1 | 29.4 |
| Monet-7B | — | 71.0 | 68.0 | — | 55.5 | 83.3 | — | 35.0 |
| CapImagine | — | 74.1 | 70.7 | — | 54.8 | **85.9** | — | — |
| LVR-8B (Matched) | 78.3 | 75.0 | 70.8 | 84.8 | 51.2 | 82.2 | 80.8 | 34.4 |
| Monet-8B (Matched) | 78.3 | 74.6 | 70.3 | 84.8 | 52.2 | 81.2 | 80.2 | 33.9 |
| **FMLR-8B (Ours)** | **86.3** | **78.9** | **75.5** | **86.5** | 58.4 | **85.9** | **83.8** | **36.4** |
| *$\Delta$ vs. Qwen3-VL-8B (Instruct)* | *+7.6* | *+2.1* | *+6.0* | *+4.2* | *+9.2* | *+3.2* | *+0.3* | *+16.7* |

### 2. Supervision, Latent Representation & Optimization Ablation (Table 2)

| Setting | MMVP | HR-4K | HR-8K | AI2D | MME-RW | V\* | TextVQA | VisPuz | **Macro** | **Mean $K$** | **Tok** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3-VL-8B-Instruct | 78.67 | 76.75 | 69.50 | 82.25 | 49.19 | 82.72 | 83.53 | 19.69 | 67.79 | — | 265.0 |
| Qwen3-VL-8B-Thinking | 76.67 | 65.75 | 64.25 | 73.90 | 44.14 | 79.06 | 78.07 | 11.13 | 61.62 | — | 422.8 |
| + Visual CoT SFT | 78.33 | 78.25 | 70.12 | 82.12 | 49.35 | 84.82 | 83.55 | 23.12 | 68.71 | — | 94.2 |
| + Auto-CoT | 77.00 | 75.62 | 68.12 | 81.83 | 49.51 | 80.63 | 86.81 | 22.43 | 67.74 | — | 143.3 |
| + Refine CoT | 80.00 | 76.00 | 69.25 | 82.97 | 49.40 | 84.29 | **87.21** | 20.80 | 68.74 | — | 126.8 |
| + Visual CoT SFT + ZebraCoT SFT | 79.00 | 73.62 | 67.25 | 79.44 | 48.93 | **85.86** | 82.98 | 30.48 | 68.45 | — | 22.8 |
| + Refine CoT SFT + ZebraCoT SFT | 79.33 | 73.25 | 68.12 | 82.55 | 45.13 | 85.34 | 82.77 | 30.99 | 68.44 | — | 18.4 |
| + Refine CoT SFT + ZebraCoT GRPO | 81.67 | 77.12 | 69.62 | 83.68 | 49.56 | 84.29 | 86.97 | 20.55 | 69.18 | — | 120.6 |
| Non-latent CoT + GRPO | 78.67 | 77.12 | 68.88 | 82.35 | 49.24 | 83.25 | 86.62 | 20.55 | 68.33 | — | 149.0 |
| + Separate Latent (SFT, 10k matched) | 66.67 | 72.25 | 66.38 | 83.06 | 44.81 | 80.10 | 67.12 | 34.76 | 64.39 | 5.27 | 33.9 |
| + Separate Latent + MSL-GRPO | 78.00 | 73.62 | 69.50 | 84.84 | 48.31 | 80.63 | 74.93 | 36.56 | 68.30 | 1.04 | 10.7 |
| + Fused Latent (SFT, 10k matched) | 77.33 | 75.00 | 69.50 | 84.78 | 49.71 | 79.58 | 78.24 | 34.76 | 68.61 | 2.79 | 12.9 |
| + Fused Latent (SFT, Stage-1) | 79.00 | 77.62 | 74.62 | 84.10 | 53.31 | 85.34 | 82.83 | 35.45 | 71.53 | 1.00 | 8.7 |
| + Fused Latent + GRPO ($R = C$) | 83.00 | 78.50 | 75.38 | 86.40 | **58.62** | 85.34 | 83.84 | **36.64** | 73.47 | 2.30 | 9.6 |
| **FMLR-8B (Fused Latent + MSL-GRPO)** | **86.33** | **78.88** | **75.50** | **86.46** | 58.42 | **85.86** | 83.77 | 36.39 | **73.95** | **1.74** | **9.0** |

### 3. Controlled Stage-2 Reward Ablation (Table 3)

| Reward Variant | MMVP | HR-4K | HR-8K | AI2D | MME-RW | V\* | TextVQA | VisPuz | **Macro** | **Mean $K$** | **Tok** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stage-1 SFT (Fused Latent) | 79.00 | 77.62 | 74.62 | 84.10 | 53.31 | 85.34 | 82.83 | 35.45 | 71.53 | 1.00 | 8.7 |
| + Stage-2 GRPO ($C$ only) | 83.00 | 78.50 | 75.38 | 86.40 | 58.62 | 85.34 | **83.84** | 36.64 | 73.47 | 2.30 | 9.6 |
| + Stage-2 GRPO ($C + L$) | 83.33 | 78.38 | 75.38 | 86.08 | 58.68 | **85.86** | 83.73 | 36.47 | 73.49 | 1.00 | 8.3 |
| + Stage-2 GRPO ($C + S$) | 83.67 | 78.62 | 75.38 | 85.72 | **59.20** | **85.86** | 83.55 | **37.16** | 73.64 | 1.01 | 8.4 |
| **FMLR-8B (`Full`: $C + S + L$)** | **86.33** | **78.88** | **75.50** | **86.46** | 58.42 | **85.86** | 83.77 | 36.39 | **73.95** | **1.74** | **9.0** |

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
| **Model (`Full`)** | [`tinnel123/FMLR-8B`](https://huggingface.co/tinnel123/FMLR-8B) | Standalone `Qwen3-VL-8B` checkpoint after Stage-1 Fused-Latent Alignment + Stage-2 `MSL-GRPO` (`safetensors`, 4 shards, `16.35 GiB`) |
| **Datasets (All Tiers)** | [`tinnel123/FMLR-Dataset`](https://huggingface.co/datasets/tinnel123/FMLR-Dataset) | Full `FMLR-400K-SFT` (`404,055`), full `FMLR-510K-EMB` (`521,043`), decontaminated training split (`70,365` S1 + `20,588` S2), and all `VisCoT` / `Zebra-CoT` / `curated_extra` image archives (`152.40 GiB`) |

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

### 3. Stage-2: Minimum-Sufficient Latent GRPO (`MSL-GRPO`)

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

"""Initialize latent reasoning boundary tokens on a pretrained HuggingFace VLM.

Adds `<latent_start>`, `<latent>`, and `</latent_end>` to the tokenizer, resizes
the model token embeddings, initializes the new rows to the mean of existing
vocabulary embeddings, and exports a Stage-1 ready checkpoint directory.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

LATENT_SPECIAL_TOKENS = ["<latent_start>", "<latent>", "</latent_end>"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Initialize FMLR special tokens on a base VLM.")
    parser.add_argument(
        "--base-model",
        type=str,
        default="Qwen/Qwen3-VL-8B-Instruct",
        help="HuggingFace model ID or local directory of the base VLM.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination directory for the initialized checkpoint.",
    )
    args = parser.parse_args()

    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=False)
    tokenizer = processor.tokenizer
    old_vocab_size = len(tokenizer)
    added = tokenizer.add_special_tokens({"additional_special_tokens": LATENT_SPECIAL_TOKENS})

    model = AutoModelForImageTextToText.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=False,
    )
    if added > 0:
        model.resize_token_embeddings(len(tokenizer))
        with torch.no_grad():
            in_emb = model.get_input_embeddings().weight
            mean_in = in_emb[:old_vocab_size].float().mean(dim=0).to(in_emb.dtype)
            in_emb[old_vocab_size:] = mean_in

            out_emb = model.get_output_embeddings()
            if out_emb is not None and out_emb.weight.data_ptr() != in_emb.data_ptr():
                mean_out = out_emb.weight[:old_vocab_size].float().mean(dim=0).to(out_emb.weight.dtype)
                out_emb.weight[old_vocab_size:] = mean_out

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir), safe_serialization=True)
    processor.save_pretrained(str(args.output_dir))
    print(f"Initialized {added} latent tokens (vocab={len(tokenizer)}) -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

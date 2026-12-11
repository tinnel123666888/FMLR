"""Low-memory tensor-streaming checkpoint & LoRA subspace merger (`model_soup`).

Supports:
1) Subspace-decoupled linear / task-vector interpolation across Stage-1 experts
   (`--parents ... --weights ... --visual-weights ... --head-weights ...`).
2) Streaming PEFT LoRA checkpoint soup merged directly onto a Stage-1/2 base model
   (`--base ... --lora-adapters ... --lora-weights ...`).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import struct

import torch

_ST_TO_TORCH = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
}


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


class LazySafetensorsDir:
    """Read individual safetensors entries on demand with O(single-tensor) RAM."""

    def __init__(self, model_dir: Path, single_name: str = "model.safetensors"):
        self.model_dir = model_dir
        idx_path = model_dir / f"{single_name}.index.json"
        if idx_path.is_file():
            self.weight_map = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        else:
            single = model_dir / single_name
            if not single.is_file():
                raise FileNotFoundError(f"No {single_name} or index found in {model_dir}")
            hdr, _ = self._read_header(single)
            self.weight_map = {k: single_name for k in hdr if k != "__metadata__"}
        self._headers: dict[str, tuple[dict, int]] = {}

    @staticmethod
    def _read_header(path: Path) -> tuple[dict, int]:
        with path.open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        return hdr, 8 + hdr_len

    def _get_header(self, shard_name: str) -> tuple[dict, int]:
        if shard_name not in self._headers:
            self._headers[shard_name] = self._read_header(self.model_dir / shard_name)
        return self._headers[shard_name]

    def read_tensor(self, key: str) -> torch.Tensor:
        shard_name = self.weight_map[key]
        hdr, data_start = self._get_header(shard_name)
        info = hdr[key]
        dtype = _ST_TO_TORCH[info["dtype"]]
        shape = info["shape"]
        s, e = info["data_offsets"]
        if e == s:
            return torch.empty(shape, dtype=dtype)
        with (self.model_dir / shard_name).open("rb") as f:
            f.seek(data_start + s)
            raw = bytearray(f.read(e - s))
        el_sz = torch.empty((), dtype=dtype).element_size()
        return torch.frombuffer(raw, dtype=dtype, count=(e - s) // el_sz).reshape(shape).clone()

    def tensor_meta(self, key: str) -> dict:
        shard_name = self.weight_map[key]
        hdr, _ = self._get_header(shard_name)
        return hdr[key]


class LazyLoRAAdapter:
    """Lazy reader for a PEFT LoRA adapter directory."""

    def __init__(self, adapter_dir: Path, coef: float, vis_coef: float | None = None):
        self.adapter_dir = adapter_dir
        self.coef = float(coef)
        self.vis_coef = float(vis_coef) if vis_coef is not None else float(coef)
        cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
        r = int(cfg["r"])
        alpha = float(cfg.get("lora_alpha", r))
        self.scale = (alpha / r) * self.coef
        self.vis_scale = (alpha / r) * self.vis_coef
        self.reader = LazySafetensorsDir(adapter_dir, single_name="adapter_model.safetensors")
        self.pairs: dict[str, tuple[str, str]] = {}
        for ak in [k for k in self.reader.weight_map if ".lora_A." in k]:
            bk = ak.replace(".lora_A.", ".lora_B.")
            if bk not in self.reader.weight_map:
                raise KeyError(f"Missing {bk} in {adapter_dir}")
            base_k = ak
            if base_k.startswith("base_model.model."):
                base_k = base_k[len("base_model.model.") :]
            base_k = base_k.replace(".lora_A.default.weight", ".weight").replace(".lora_A.weight", ".weight")
            self.pairs[base_k] = (ak, bk)
            if base_k.startswith("model."):
                self.pairs[base_k[len("model.") :]] = (ak, bk)
            else:
                self.pairs["model." + base_k] = (ak, bk)

    def _eff_scale(self, base_key: str) -> float:
        return self.vis_scale if "visual." in base_key else self.scale

    def has_delta(self, base_key: str) -> bool:
        return base_key in self.pairs and abs(self._eff_scale(base_key)) > 1e-12

    def compute_delta(self, base_key: str) -> torch.Tensor:
        ak, bk = self.pairs[base_key]
        a = self.reader.read_tensor(ak).float()
        b = self.reader.read_tensor(bk).float()
        return (b @ a).mul_(self._eff_scale(base_key))


def main() -> int:
    ap = argparse.ArgumentParser(description="Subspace checkpoint & LoRA soup merger for FMLR.")
    ap.add_argument("--parents", nargs="*", default=None, help="Parent HF checkpoint directories.")
    ap.add_argument("--weights", nargs="*", type=float, default=None, help="Language backbone weights.")
    ap.add_argument("--visual-weights", nargs="*", type=float, default=None, help="Vision encoder/merger weights.")
    ap.add_argument("--head-weights", nargs="*", type=float, default=None, help="Embedding / LM head weights.")
    ap.add_argument("--base", type=Path, default=None, help="Base checkpoint for task-vector or LoRA soup.")
    ap.add_argument("--lora-adapters", nargs="*", default=None, help="PEFT LoRA adapter directories.")
    ap.add_argument("--lora-weights", nargs="*", type=float, default=None, help="Interpolation weights for LoRA soup.")
    ap.add_argument("--lora-visual-weights", nargs="*", type=float, default=None)
    ap.add_argument("--preserve-special-from", type=int, default=None, help="Preserve special token rows [idx:] from parent 0.")
    ap.add_argument("--out", type=Path, required=True, help="Output merged checkpoint directory.")
    args = ap.parse_args()

    lora_objs: list[LazyLoRAAdapter] = []
    if args.lora_adapters:
        if not args.lora_weights or len(args.lora_adapters) != len(args.lora_weights):
            raise ValueError("--lora-weights must match length of --lora-adapters")
        lvw = args.lora_visual_weights or [None] * len(args.lora_adapters)
        for ad, lw, vw in zip(args.lora_adapters, args.lora_weights, lvw):
            ad_p = Path(ad)
            if (ad_p / "adapter" / "adapter_config.json").is_file():
                ad_p = ad_p / "adapter"
            lora_objs.append(LazyLoRAAdapter(ad_p, lw, vis_coef=vw))

    if args.parents:
        parents = [Path(p) for p in args.parents]
        weights = [float(w) for w in (args.weights or [])]
        if len(parents) != len(weights) or not parents:
            raise ValueError("--parents and --weights must have equal positive length")
    else:
        if args.base is None or not lora_objs:
            raise ValueError("Provide --parents or (--base and --lora-adapters)")
        parents = [args.base]
        weights = [1.0]

    visual_weights = [float(w) for w in args.visual_weights] if args.visual_weights else None
    head_weights = [float(w) for w in args.head_weights] if args.head_weights else None
    use_task_vector = args.base is not None and bool(args.parents)

    tmp_out = args.out.with_name(args.out.name + "_tmp")
    if tmp_out.exists():
        shutil.rmtree(tmp_out)
    tmp_out.mkdir(parents=True, exist_ok=True)

    for f in parents[0].iterdir():
        if f.is_file() and not f.name.endswith((".safetensors", ".pt")):
            shutil.copy2(f, tmp_out / f.name)

    readers = [LazySafetensorsDir(p) for p in parents]
    base_reader = LazySafetensorsDir(args.base) if use_task_vector else None

    shard_to_keys: dict[str, list[str]] = {}
    for k, sh in readers[0].weight_map.items():
        shard_to_keys.setdefault(sh, []).append(k)

    lora_applied_keys = 0
    for sh_name, keys in sorted(shard_to_keys.items()):
        keys = sorted(keys)
        header: dict = {"__metadata__": {"format": "pt"}}
        offset = 0
        for k in keys:
            meta = readers[0].tensor_meta(k)
            s, e = meta["data_offsets"]
            nbytes = e - s
            header[k] = {"dtype": meta["dtype"], "shape": meta["shape"], "data_offsets": [offset, offset + nbytes]}
            offset += nbytes
        hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        pad = (-len(hdr_bytes)) % 8
        if pad:
            hdr_bytes += b" " * pad

        with (tmp_out / sh_name).open("wb") as out_f:
            out_f.write(struct.pack("<Q", len(hdr_bytes)))
            out_f.write(hdr_bytes)
            for k in keys:
                if head_weights is not None and ("embed_tokens" in k or "lm_head" in k):
                    cur_w = head_weights
                elif visual_weights is not None and "visual." in k:
                    cur_w = visual_weights
                else:
                    cur_w = weights
                t0 = readers[0].read_tensor(k)
                orig_dtype = t0.dtype
                if not t0.is_floating_point():
                    merged = t0
                else:
                    if base_reader is not None:
                        b = base_reader.read_tensor(k).float()
                        acc = b.clone().add_(t0.float() - b, alpha=cur_w[0])
                        del t0
                        for w, r in zip(cur_w[1:], readers[1:]):
                            acc.add_(r.read_tensor(k).float() - b, alpha=w)
                        del b
                    else:
                        p0_f = t0.float()
                        special_slice = None
                        if (
                            args.preserve_special_from is not None
                            and p0_f.ndim == 2
                            and p0_f.shape[0] > args.preserve_special_from
                            and ("embed_tokens" in k or "lm_head" in k)
                        ):
                            special_slice = p0_f[args.preserve_special_from :].clone()
                        acc = p0_f.mul_(cur_w[0])
                        del t0
                        for w, r in zip(cur_w[1:], readers[1:]):
                            acc.add_(r.read_tensor(k).float(), alpha=w)
                        if special_slice is not None:
                            acc[args.preserve_special_from :] = special_slice

                    applied = False
                    for lo in lora_objs:
                        if lo.has_delta(k):
                            acc.add_(lo.compute_delta(k))
                            applied = True
                    if applied:
                        lora_applied_keys += 1
                    merged = acc.to(orig_dtype)
                    del acc

                mc = merged.contiguous()
                if mc.numel() > 0:
                    out_f.write(memoryview(mc.reshape(-1).view(torch.uint8).numpy()))
                del merged, mc

    if args.out.exists():
        shutil.rmtree(args.out)
    os.replace(tmp_out, args.out)
    print(f"[{utc_now()}] Merged checkpoint saved -> {args.out} (lora_keys={lora_applied_keys})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

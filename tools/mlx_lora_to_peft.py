"""Convert an MLX LoRA adapter into a PEFT adapter directory.

llama.cpp's convert_lora_to_gguf.py wants `adapter_model.safetensors` with
`...lora_A.weight` / `...lora_B.weight` keys in (rank, in) / (out, rank) layout.
MLX saves `...lora_a` / `...lora_b` in (in, rank) / (rank, out) layout, so both
the name and the orientation differ. This rewrites one into the other.

usage: mlx_lora_to_peft.py <mlx_adapter_dir> <out_dir> [--alpha N] [--vlm-prefix]
"""
from __future__ import annotations

import argparse
import json
import os

from safetensors.torch import load_file, save_file


def convert(src: str, dst: str, alpha: float, keep_vlm_prefix: bool) -> dict:
    weights = load_file(os.path.join(src, "adapters.safetensors"), device="cpu")
    cfg = json.load(open(os.path.join(src, "adapter_config.json")))

    out: dict = {}
    targets: set[str] = set()
    for name, tensor in weights.items():
        if name.endswith(".lora_a"):
            base, kind = name[: -len(".lora_a")], "A"
        elif name.endswith(".lora_b"):
            base, kind = name[: -len(".lora_b")], "B"
        else:
            continue
        if not keep_vlm_prefix and base.startswith("language_model."):
            base = base[len("language_model."):]
        # MLX: A is (in, rank), B is (rank, out). PEFT/gguf want the transpose.
        new = f"base_model.model.{base}.lora_{kind}.weight"
        out[new] = tensor.T.contiguous()
        targets.add(base.rsplit(".", 1)[-1])

    os.makedirs(dst, exist_ok=True)
    save_file(out, os.path.join(dst, "adapter_model.safetensors"))

    rank = int(cfg["lora_parameters"]["rank"])
    scale = float(cfg["lora_parameters"]["scale"])
    peft_cfg = {
        "base_model_name_or_path": cfg.get("model", ""),
        "r": rank,
        "lora_alpha": alpha if alpha else rank * scale,
        "lora_dropout": float(cfg["lora_parameters"].get("dropout", 0.0)),
        "bias": "none",
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "target_modules": sorted(targets),
    }
    json.dump(peft_cfg, open(os.path.join(dst, "adapter_config.json"), "w"), indent=2)
    return {"tensors": len(out), "rank": rank, "lora_alpha": peft_cfg["lora_alpha"],
            "target_modules": peft_cfg["target_modules"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--alpha", type=float, default=0.0,
                    help="override lora_alpha (default: rank * mlx scale)")
    ap.add_argument("--vlm-prefix", action="store_true",
                    help="keep the language_model. prefix (VLM checkpoints)")
    a = ap.parse_args()
    info = convert(a.src, a.dst, a.alpha, a.vlm_prefix)
    print(json.dumps(info, indent=2))

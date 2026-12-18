"""Zero-dependency pure-PyTorch W8A16 (per-channel int8 + fp16 scale) LoRA merger & loader.

Designed specifically for Kaggle offline 2x Tesla T4 (2 x 15.64 GB, sm_75, no bitsandbytes, no peft):
  - Merges LoRA adapters directly into the unwrapped text backbone (drops vision_tower + lm_head).
  - Quantizes all backbone nn.Linear weights per-output-channel to int8 + fp16 scale (~2x smaller VRAM & disk).
  - Loads directly onto 1x T4 (<=14B models) or splits layers across 2x T4 (24B-32B models) with zero external deps.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file


class W8A16Linear(nn.Module):
    """Pure-PyTorch per-channel int8 weight, fp16/bf16 activation Linear (zero custom CUDA ops)."""

    def __init__(self, in_features: int, out_features: int, has_bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight", torch.empty((out_features, in_features), dtype=torch.int8))
        self.register_buffer("scale", torch.empty((out_features, 1), dtype=torch.float16))
        if has_bias:
            self.register_buffer("bias", torch.empty((out_features,), dtype=torch.float16))
        else:
            self.register_buffer("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.to(dtype=x.dtype) * self.scale.to(dtype=x.dtype)
        b = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


def _replace_linear_with_w8a16(module: nn.Module, min_elements: int = 4096) -> int:
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and child.weight.numel() >= min_elements:
            setattr(
                module,
                name,
                W8A16Linear(child.in_features, child.out_features, has_bias=(child.bias is not None)),
            )
            replaced += 1
        else:
            replaced += _replace_linear_with_w8a16(child, min_elements=min_elements)
    return replaced


def export_merged_w8a16(
    base_model_name: str,
    adapter_dir: Path,
    out_dir: Path,
    min_elements: int = 4096,
    max_shard_gb: float = 4.0,
) -> dict[str, Any]:
    """Merge LoRA adapter into unwrapped text backbone on CPU and export sharded W8A16 safetensors."""
    from peft import PeftModel
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base = AutoModel.from_pretrained(base_model_name, dtype=torch.float16, low_cpu_mem_usage=True)
    if hasattr(base, "language_model"):
        wrapper = base
        base = wrapper.language_model
        del wrapper
        gc.collect()

    peft_model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False)
    merged = peft_model.merge_and_unload()
    merged.eval()

    # Save text config & tokenizer
    merged.config.save_pretrained(str(out_dir))
    tok = AutoTokenizer.from_pretrained(base_model_name)
    tok.save_pretrained(str(out_dir))

    # Quantize Linear weights to per-channel symmetric int8 + fp16 scale
    linear_weight_keys = {
        f"{name}.weight"
        for name, mod in merged.named_modules()
        if isinstance(mod, nn.Linear) and mod.weight.numel() >= min_elements
    }
    quant_state: dict[str, torch.Tensor] = {}
    n_quant = 0
    total_bytes = 0
    for k, v in merged.state_dict().items():
        t = v.detach().cpu()
        if k in linear_weight_keys:
            w_f = t.float()
            scale = w_f.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
            w_q = (w_f / scale).round().clamp(-127, 127).to(torch.int8).contiguous()
            s_fp16 = scale.to(torch.float16).contiguous()
            quant_state[k] = w_q
            quant_state[k[: -len(".weight")] + ".scale"] = s_fp16
            total_bytes += w_q.numel() + s_fp16.numel() * 2
            n_quant += 1
        else:
            if t.is_floating_point():
                t = t.to(torch.float16)
            t = t.contiguous()
            quant_state[k] = t
            total_bytes += t.numel() * t.element_size()

    del merged, peft_model, base
    gc.collect()

    # Save sharded safetensors (keeps peak RAM low during Kaggle load)
    max_shard_bytes = int(max_shard_gb * (1024**3))
    shards: list[dict[str, torch.Tensor]] = []
    cur: dict[str, torch.Tensor] = {}
    cur_b = 0
    for k, t in quant_state.items():
        tb = t.numel() * t.element_size()
        if cur and cur_b + tb > max_shard_bytes:
            shards.append(cur)
            cur = {}
            cur_b = 0
        cur[k] = t
        cur_b += tb
    if cur:
        shards.append(cur)

    shard_files = []
    for idx, sh in enumerate(shards):
        fname = f"w8a16_{idx:02d}_of_{len(shards):02d}.safetensors"
        save_file(sh, str(out_dir / fname))
        shard_files.append(fname)

    # Copy cls_head.pt & optional layer_mix.pt
    for extra in ("cls_head.pt", "layer_mix.pt"):
        src = Path(adapter_dir) / extra
        if src.exists():
            torch.save(torch.load(src, map_location="cpu", weights_only=True), out_dir / extra)

    meta = {
        "base_model_name": base_model_name,
        "min_elements": min_elements,
        "n_quant_linears": n_quant,
        "total_mb": round(total_bytes / (1024**2), 1),
        "shards": shard_files,
    }
    (out_dir / "w8a16_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def load_w8a16_classifier(
    model_dir: Path,
    device: str = "cuda:0",
    split_two_gpus: bool = False,
    attn_impl: str = "sdpa",
) -> tuple[nn.Module, nn.Linear, dict[str, Any]]:
    """Load a W8A16 exported text backbone + cls_head onto 1 GPU or split across cuda:0 + cuda:1."""
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModel

    model_dir = Path(model_dir)
    meta = json.loads((model_dir / "w8a16_meta.json").read_text())
    cfg = AutoConfig.from_pretrained(str(model_dir))
    cfg.use_cache = False
    if hasattr(cfg, "_attn_implementation"):
        cfg._attn_implementation = attn_impl

    with init_empty_weights():
        backbone = AutoModel.from_config(cfg, attn_implementation=attn_impl)
        _replace_linear_with_w8a16(backbone, min_elements=int(meta["min_elements"]))

    # Map parameter/buffer names to target devices
    n_layers = getattr(cfg, "num_hidden_layers", 0)
    mid = n_layers // 2

    def _target_dev(key: str) -> str:
        if not split_two_gpus or torch.cuda.device_count() < 2:
            return device
        if key.startswith("layers."):
            parts = key.split(".")
            if len(parts) > 1 and parts[1].isdigit():
                return "cuda:0" if int(parts[1]) < mid else "cuda:1"
        if key.startswith("norm."):
            return "cuda:1"
        return "cuda:0"

    # Stream tensors straight from safetensors shards to GPU
    loaded_keys: set[str] = set()
    for fname in meta["shards"]:
        with safe_open(str(model_dir / fname), framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                dev = _target_dev(k)
                # Walk module path and assign param/buffer directly
                parts = k.split(".")
                mod = backbone
                for p in parts[:-1]:
                    mod = getattr(mod, p)
                leaf = parts[-1]
                if leaf in mod._parameters:
                    mod._parameters[leaf] = nn.Parameter(t.to(dev), requires_grad=False)
                else:
                    mod._buffers[leaf] = t.to(dev)
                loaded_keys.add(k)

    # Materialize any remaining meta buffers (e.g. rotary inv_freq) on the right device
    for name, mod in backbone.named_modules():
        dev = _target_dev(name + ".x")
        for bname, buf in list(mod._buffers.items()):
            if buf is not None and buf.device.type == "meta":
                mod._buffers[bname] = torch.zeros(buf.shape, dtype=buf.dtype, device=dev)
    if hasattr(backbone, "rotary_emb"):
        backbone.rotary_emb.to("cuda:0" if split_two_gpus else device)

    # If splitting across 2 GPUs, attach lightweight forward pre-hook on layer `mid` and `norm`
    if split_two_gpus and torch.cuda.device_count() >= 2 and hasattr(backbone, "layers"):
        def _move_to_cuda1(_mod, args, kwargs):
            new_args = tuple(a.to("cuda:1") if isinstance(a, torch.Tensor) else a for a in args)
            new_kw = {}
            for k, v in kwargs.items():
                if isinstance(v, torch.Tensor):
                    new_kw[k] = v.to("cuda:1")
                elif isinstance(v, tuple):
                    new_kw[k] = tuple(x.to("cuda:1") if isinstance(x, torch.Tensor) else x for x in v)
                else:
                    new_kw[k] = v
            return new_args, new_kw

        backbone.layers[mid].register_forward_pre_hook(_move_to_cuda1, with_kwargs=True)

    backbone.eval()
    head_sd = torch.load(model_dir / "cls_head.pt", map_location="cpu", weights_only=True)
    head_dev = "cuda:1" if (split_two_gpus and torch.cuda.device_count() >= 2) else device
    out_dim, in_dim = head_sd["weight"].shape
    cls_head = nn.Linear(in_dim, out_dim).to(head_dev)
    cls_head.load_state_dict(head_sd)
    cls_head.eval()
    return backbone, cls_head, meta

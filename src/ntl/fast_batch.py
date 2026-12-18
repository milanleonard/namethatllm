"""High-throughput pre-tokenization, dynamic token-budget bucketing, async pinned prefetch,
panel batching (C1), Liger & selective GC helpers.

Shared by train_llm.py and train_encoder.py on RTX 3060 Ti (8 GB), RTX 5080 (16 GB),
and 80-96 GB A100 / H100 / RTX PRO 6000 Blackwell GPUs.
"""
from __future__ import annotations

import queue
import threading
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn


def pretokenize_texts(texts: list[str], tokenizer, max_len: int) -> list[np.ndarray]:
    """Fast parallel Rust tokenization once up front (never inside the training loop).

    Rows are int32 arrays, not lists of Python ints: ~4 bytes a token instead of ~36 (458k rows: ~0.5 GB, not ~4 GB).
    """
    out: list[np.ndarray] = []
    chunk = 16384
    for i in range(0, len(texts), chunk):
        enc = tokenizer(
            texts[i : i + chunk],
            truncation=True,
            max_length=max_len,
            add_special_tokens=True,
            padding=False,
        )
        out.extend(np.asarray(ids, dtype=np.int32) for ids in enc["input_ids"])
    return out


def _collate_indices(
    b_idx: list[int],
    ids_list: list[np.ndarray],
    lens: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    pad_id: int,
    pad_mult: int,
    pin_memory: bool = False,
    panel_ids: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fast NumPy-backed batch collation with optional pinned CPU memory for async H2D DMA."""
    bsz = len(b_idx)
    max_l = max(int(lens[i]) for i in b_idx)
    max_l = ((max_l + pad_mult - 1) // pad_mult) * pad_mult

    x_np = np.full((bsz, max_l), pad_id, dtype=np.int64)
    mask_np = np.zeros((bsz, max_l), dtype=np.int64)
    last_np = np.empty(bsz, dtype=np.int64)
    idx_arr = np.asarray(b_idx, dtype=np.int64)
    y_np = labels[idx_arr].astype(np.int64, copy=True)
    w_np = weights[idx_arr].astype(np.float32, copy=True)

    for row, i in enumerate(b_idx):
        seq = ids_list[i]
        L = len(seq)
        x_np[row, :L] = seq
        mask_np[row, :L] = 1
        last_np[row] = L - 1

    batch: dict[str, Any] = {
        "input_ids": torch.from_numpy(x_np),
        "attention_mask": torch.from_numpy(mask_np),
        "last_pos": torch.from_numpy(last_np),
        "labels": torch.from_numpy(y_np),
        "weights": torch.from_numpy(w_np),
    }
    if pin_memory:
        for k, v in batch.items():
            batch[k] = v.pin_memory()
    if panel_ids is not None:
        batch["panel_ids"] = panel_ids[idx_arr]
    return batch


def _prefetch_batches(
    batches: list[list[int]],
    collate_fn,
    prefetch: int = 2,
) -> Iterator[dict[str, Any]]:
    """Yield collated batches using a lightweight background producer thread (overlaps CPU prep with GPU)."""
    if prefetch <= 0 or len(batches) <= 2:
        for b in batches:
            yield collate_fn(b)
        return

    q: queue.Queue[Any] = queue.Queue(maxsize=prefetch)
    stop_ev = threading.Event()
    sentinel = object()

    def _producer() -> None:
        try:
            for b in batches:
                if stop_ev.is_set():
                    break
                item = collate_fn(b)
                while not stop_ev.is_set():
                    try:
                        q.put(item, timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            q.put(exc)
        finally:
            while True:
                try:
                    q.put(sentinel, timeout=0.1)
                    break
                except queue.Full:
                    if stop_ev.is_set():
                        break

    t = threading.Thread(target=_producer, daemon=True)
    t.start()
    try:
        while True:
            item = q.get()
            if item is sentinel:
                break
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop_ev.set()
        try:
            while not q.empty():
                q.get_nowait()
        except Exception:
            pass
        t.join(timeout=2.0)


class TokenBudgetBatcher:
    """Megabatch length-bucketed dynamic token-budget batcher with async pinned prefetch.

    Shuffles indices into megabatches of `mega_size`, sorts by token length inside each
    megabatch, groups into microbatches up to `max_tokens` (padded to `pad_mult`), and
    shuffles the microbatch order every epoch. Cuts padding waste from ~35-48% to ~3-6%.
    """

    def __init__(
        self,
        ids_list: list[np.ndarray] | list[list[int]],
        labels: np.ndarray,
        weights: np.ndarray | None,
        pad_id: int,
        max_tokens: int = 2048,
        pad_mult: int = 16,
        max_bs: int = 256,
        shuffle: bool = True,
        mega_size: int = 2048,
        seed: int = 42,
        pin_memory: bool = True,
        prefetch: int = 2,
    ):
        self.ids_list = ids_list
        self.labels = np.asarray(labels, dtype=np.int64)
        self.weights = (
            np.ones(len(ids_list), dtype=np.float32)
            if weights is None
            else np.asarray(weights, dtype=np.float32)
        )
        self.lens = np.array([len(x) for x in ids_list], dtype=np.int32)
        self.pad_id = int(pad_id)
        self.max_tokens = int(max_tokens)
        self.pad_mult = int(pad_mult)
        self.max_bs = int(max_bs)
        self.shuffle = bool(shuffle)
        self.mega_size = int(mega_size)
        self.base_seed = int(seed)
        self.pin_memory = bool(pin_memory and torch.cuda.is_available())
        self.prefetch = int(prefetch)
        self.epoch = 0
        self._last_n_batches = max(1, int(np.ceil(self.lens.sum() / max(1, self.max_tokens))))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _plan_batches(self) -> list[list[int]]:
        n = len(self.ids_list)
        if self.shuffle:
            rng = np.random.default_rng(self.base_seed + self.epoch * 1009)
            perm = rng.permutation(n)
        else:
            perm = np.arange(n)

        batches: list[list[int]] = []
        mega = self.mega_size if self.shuffle else n
        for start in range(0, n, mega):
            chunk = perm[start : start + mega]
            if self.shuffle:
                chunk = chunk[np.argsort(self.lens[chunk], kind="mergesort")]
            cur: list[int] = []
            cur_max = 0
            for idx in chunk:
                l = int(self.lens[idx])
                new_max = max(cur_max, l)
                padded_max = ((new_max + self.pad_mult - 1) // self.pad_mult) * self.pad_mult
                if cur and (padded_max * (len(cur) + 1) > self.max_tokens or len(cur) >= self.max_bs):
                    batches.append(cur)
                    cur = [int(idx)]
                    cur_max = l
                else:
                    cur.append(int(idx))
                    cur_max = new_max
            if cur:
                batches.append(cur)

        if self.shuffle:
            rng = np.random.default_rng(self.base_seed + self.epoch * 7919 + 17)
            rng.shuffle(batches)
        self._last_n_batches = len(batches)
        return batches

    def __len__(self) -> int:
        return self._last_n_batches

    def __iter__(self) -> Iterator[dict[str, Any]]:
        batches = self._plan_batches()
        return _prefetch_batches(
            batches,
            lambda b: _collate_indices(
                b,
                self.ids_list,
                self.lens,
                self.labels,
                self.weights,
                self.pad_id,
                self.pad_mult,
                pin_memory=self.pin_memory,
            ),
            prefetch=self.prefetch,
        )


class PanelBudgetBatcher:
    """Groups passages sharing a prompt_canon into whole-prompt panels for C1 topic-erasure training.

    Panels with >= min_panel_size distinct models stay together inside a microbatch (up to max_tokens).
    Rows without prompt groups (or singletons) are bucketed normally so every row is seen once/epoch.
    """

    def __init__(
        self,
        ids_list: list[np.ndarray] | list[list[int]],
        labels: np.ndarray,
        weights: np.ndarray | None,
        panel_ids: np.ndarray,
        pad_id: int,
        max_tokens: int = 4096,
        pad_mult: int = 16,
        max_bs: int = 256,
        min_panel_size: int = 4,
        seed: int = 42,
        pin_memory: bool = True,
        prefetch: int = 2,
    ):
        self.ids_list = ids_list
        self.labels = np.asarray(labels, dtype=np.int64)
        self.weights = (
            np.ones(len(ids_list), dtype=np.float32)
            if weights is None
            else np.asarray(weights, dtype=np.float32)
        )
        self.panel_ids = np.asarray(panel_ids)
        self.lens = np.array([len(x) for x in ids_list], dtype=np.int32)
        self.pad_id = int(pad_id)
        self.max_tokens = int(max_tokens)
        self.pad_mult = int(pad_mult)
        self.max_bs = int(max_bs)
        self.min_panel_size = int(min_panel_size)
        self.base_seed = int(seed)
        self.pin_memory = bool(pin_memory and torch.cuda.is_available())
        self.prefetch = int(prefetch)
        self.epoch = 0
        self._last_n_batches = max(1, int(np.ceil(self.lens.sum() / max(1, self.max_tokens))))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _plan_batches(self) -> list[list[int]]:
        rng = np.random.default_rng(self.base_seed + self.epoch * 1009)
        by_p: dict[Any, list[int]] = {}
        for i, p in enumerate(self.panel_ids):
            by_p.setdefault(p, []).append(i)

        panels: list[list[int]] = []
        singles: list[int] = []
        for p, idxs in by_p.items():
            # Keep at most 1 row per model per panel chunk for clean CLIP column-softmax
            if p is not None and str(p) != "" and str(p) != "nan" and len(idxs) >= self.min_panel_size:
                rng.shuffle(idxs)
                seen_lbl: set[int] = set()
                main_p: list[int] = []
                for i in idxs:
                    lbl = int(self.labels[i])
                    if lbl not in seen_lbl:
                        seen_lbl.add(lbl)
                        main_p.append(i)
                    else:
                        singles.append(i)
                if len(main_p) >= self.min_panel_size:
                    panels.append(main_p)
                else:
                    singles.extend(main_p)
            else:
                singles.extend(idxs)

        rng.shuffle(panels)
        # Sort panels by max length inside megabatches of 64 so packed panels share similar seqlen (~15% faster!)
        sorted_panels: list[list[int]] = []
        for s in range(0, len(panels), 64):
            chunk = panels[s : s + 64]
            chunk.sort(key=lambda p_idx: max(int(self.lens[i]) for i in p_idx))
            sorted_panels.extend(chunk)
        panels = sorted_panels
        batches: list[list[int]] = []

        # Pack whole panels into max_tokens (splitting giant panels only if a single panel > max_tokens)
        cur: list[int] = []
        cur_max = 0
        for p_idx in panels:
            p_max = max(int(self.lens[i]) for i in p_idx)
            padded_p = ((p_max + self.pad_mult - 1) // self.pad_mult) * self.pad_mult
            # If single panel itself exceeds max_tokens, subsample into chunks that fit
            if padded_p * len(p_idx) > self.max_tokens:
                if cur:
                    batches.append(cur)
                    cur, cur_max = [], 0
                max_k = max(2, self.max_tokens // max(padded_p, 1))
                for s in range(0, len(p_idx), max_k):
                    batches.append(p_idx[s : s + max_k])
                continue

            new_max = max(cur_max, p_max)
            padded_new = ((new_max + self.pad_mult - 1) // self.pad_mult) * self.pad_mult
            if cur and (padded_new * (len(cur) + len(p_idx)) > self.max_tokens or len(cur) + len(p_idx) > self.max_bs):
                batches.append(cur)
                cur = list(p_idx)
                cur_max = p_max
            else:
                cur.extend(p_idx)
                cur_max = new_max
        if cur:
            batches.append(cur)

        # Length-bucket remaining singleton rows
        if singles:
            s_arr = np.asarray(singles, dtype=np.int64)
            s_arr = s_arr[rng.permutation(len(s_arr))]
            for start in range(0, len(s_arr), 2048):
                chunk = s_arr[start : start + 2048]
                chunk = chunk[np.argsort(self.lens[chunk], kind="mergesort")]
                scur: list[int] = []
                smax = 0
                for idx in chunk:
                    l = int(self.lens[idx])
                    nmax = max(smax, l)
                    pmax = ((nmax + self.pad_mult - 1) // self.pad_mult) * self.pad_mult
                    if scur and (pmax * (len(scur) + 1) > self.max_tokens or len(scur) >= self.max_bs):
                        batches.append(scur)
                        scur = [int(idx)]
                        smax = l
                    else:
                        scur.append(int(idx))
                        smax = nmax
                if scur:
                    batches.append(scur)

        rng.shuffle(batches)
        self._last_n_batches = len(batches)
        return batches

    def __len__(self) -> int:
        return self._last_n_batches

    def __iter__(self) -> Iterator[dict[str, Any]]:
        batches = self._plan_batches()
        return _prefetch_batches(
            batches,
            lambda b: _collate_indices(
                b,
                self.ids_list,
                self.lens,
                self.labels,
                self.weights,
                self.pad_id,
                self.pad_mult,
                pin_memory=self.pin_memory,
                panel_ids=self.panel_ids,
            ),
            prefetch=self.prefetch,
        )


def maybe_apply_liger(model_name: str) -> str | None:
    """Apply Liger fused Triton kernels matching the model architecture if installed."""
    try:
        import liger_kernel.transformers.monkey_patch as mp
    except Exception:
        return None

    low = model_name.lower()
    mapping = [
        ("elephant", "apply_liger_kernel_to_qwen3_5"),
        ("qwen3.5", "apply_liger_kernel_to_qwen3_5"),
        ("qwen3_5", "apply_liger_kernel_to_qwen3_5"),
        ("qwen3", "apply_liger_kernel_to_qwen3"),
        ("qwen2", "apply_liger_kernel_to_qwen2"),
        ("gemma-3", "apply_liger_kernel_to_gemma3_text"),
        ("gemma3", "apply_liger_kernel_to_gemma3_text"),
        ("gemma-2", "apply_liger_kernel_to_gemma2"),
        ("llama", "apply_liger_kernel_to_llama"),
        ("ministral", "apply_liger_kernel_to_ministral"),
        ("mistral", "apply_liger_kernel_to_mistral"),
        ("glm", "apply_liger_kernel_to_glm4"),
        ("olmo-2", "apply_liger_kernel_to_olmo2"),
        ("olmo2", "apply_liger_kernel_to_olmo2"),
        ("phi-3", "apply_liger_kernel_to_phi3"),
        ("phi-4", "apply_liger_kernel_to_phi3"),
        ("smollm3", "apply_liger_kernel_to_smollm3"),
    ]
    for substr, fn_name in mapping:
        if substr in low and hasattr(mp, fn_name):
            getattr(mp, fn_name)()
            return fn_name
    return None


def apply_selective_gc(backbone: nn.Module, gc_stride: int) -> None:
    """Configure gradient checkpointing: 0=off, 1=every layer, k>1=every k-th layer."""
    if gc_stride <= 0:
        return
    if gc_stride == 1:
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        return
    from torch.utils.checkpoint import checkpoint

    layers = getattr(backbone, "layers", None)
    if layers is None and hasattr(backbone, "model"):
        layers = getattr(backbone.model, "layers", None)
    if layers is None:
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        return
    for i, layer in enumerate(layers):
        if i % gc_stride == 0:
            orig_fwd = layer.forward

            def _make_wrapped(fn):
                def wrapped(*args, **kwargs):
                    if torch.is_grad_enabled():
                        return checkpoint(lambda *a: fn(*a, **kwargs), *args, use_reentrant=False)
                    return fn(*args, **kwargs)

                return wrapped

            layer.forward = _make_wrapped(orig_fwd)

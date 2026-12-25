"""MiniMax H3 LoRA at run time: a low-rank path added to the output, in float32 (台帳 §1-104).

What it computes, per target Linear (``blocks.{i}`` and ``token_refiner.blocks.{j}``
x ``attn.qkv_proj`` / ``attn.out_proj`` / ``mlp.fc1`` / ``mlp.fc2``)::

    y = bf16( f32(base(x)) + sum_k s_k * (f32(x) @ A_k^T) @ B_k^T ),   s_k = strength_k * alpha_k / rank_k

(1.0 instead of ``alpha / rank`` when the file has no alpha). A LoRA with its own
audio strength takes that one as ``strength_k`` on the audio rows of the packed
sequence (``H3SeqLayout.audio_side``) of ``blocks.{i}``; every other row, and the
token refiner (text only), keeps ``strength_k``. The int8 weights
are never touched; A and B stay on the module as CPU buffers in the file's
dtype (BF16 / F16 / F32) and are lifted to float32 at each call (exact). The
LoRA reads the RAW ``x`` (ConvRot's rotation lives inside the int8 kernel).

How it is wired (Docs/MINIMAX_H3_DESIGN.md §6.6):

* ``attach`` registers ``_lora_A_{k}`` / ``_lora_B_{k}`` as NON-persistent
  buffers on each target (so block swap, the prefetch arenas, ``_park_dit``
  and ``drop_to_meta`` carry them with the block, and the state dict does not
  change), a ``_lora_specs`` list, and ONE forward hook per module that calls
  :func:`apply` on every ``Module.__call__``;
* The quantized Linear's ``forward_rows`` (VRAM 16GB mode's qkv, which does not go
  through ``__call__``) calls :func:`apply` itself with its ``[n0, n1)`` rows of
  B, and ``lowvram.block_forward`` computes ``s_k * (f32(h) @ A_k^T)`` once per block
  (:func:`xa_for`) instead of once per head group; ``forward_rows_q`` (the same
  rows on the input quantized once per block, 台帳 §1-105 ①) no longer has the
  input and calls :func:`apply` with ``x=None`` and that ``xa``;
* a LoRA whose audio strength differs from its strength: ``attach`` puts ONE
  :class:`LoraRows` on the DiT and on the modules it reaches; ``H3DiT.forward``
  writes the audio rows into it, ``lowvram.block_forward`` the first row of each
  FFN chunk, and :func:`_scaled` reads both. Without such a LoRA there is none;
* ``detach`` removes all of it (``delattr``, so ``_non_persistent_buffers_set``
  is cleaned too, and ``handle.remove()``). It MUST run after the prefetch
  teardown: ``_release`` writes ``mod._buffers[name]`` back by name.

Same shapes on both paths (bit identity off == VRAM 16GB mode by construction):
rows in ``lowvram.row_chunks(M, VRAM16_ROW_CHUNK)``, output columns in
``LORA_COL_CHUNK`` (= one head group's q / k / v rows of the stacked qkv
weight), ranks in ``_Spec.used`` (the ranks to multiply; a qkv B joined from
separate q, k and v LoRAs is block diagonal, so a third of them). The row
chunks read ``constants.VRAM16_ROW_CHUNK``, not the job's
``Vram16Plan.row_chunk``, so the two must stay equal for off == on (the tests
that shrink one shrink both). A job without LoRA never reaches this module: no
buffer, no hook.

No ``except`` in :func:`apply`: a failure is a failed job.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn

import h3_lora_format
import sft_quant_format
from engine_h3 import constants as _C
from engine_h3.quant_linear import H3QuantLinear

_TORCH_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
assert tuple(_TORCH_DTYPES) == h3_lora_format.H3_LORA_DTYPES   # one list of accepted dtypes

_SPECS = "_lora_specs"
_HOOK = "_lora_hook"
_ROWS = "_lora_rows"


@dataclass
class LoraRows:
    """Where the rows a module sees lie in the packed sequence."""

    audio: slice | None = None   # the sequence rows that take ``_Spec.audio_scale``; set by every ``H3DiT.forward``
    first: int = 0               # the sequence row of the module's x[0]: 0, or the FFN row chunk's start


@dataclass
class H3LoraFile:
    """One LoRA file read into CPU tensors (the file's dtype)."""

    name: str                       # file name only (the report goes into the mp4's metadata)
    layout: str                     # h3_lora_format.H3LoraKeyMap.layout
    dtype: str                      # "BF16" / "F16" / "F32", or "+"-joined when mixed, "" when no pair
    #: canonical module name -> (A [r, in], B [out, r], alpha / r or 1.0)
    modules: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = field(default_factory=dict)
    skipped: list[dict] = field(default_factory=list)   # [{"module", "reason"}]


@dataclass(frozen=True)
class _Spec:
    k: int
    a: str              # buffer names on the module
    b: str
    scale: float          # strength * alpha / rank
    dtype_a: torch.dtype  # the file's dtypes; the buffers must still hold them at every call
    dtype_b: torch.dtype
    rank: int
    #: per LORA_COL_CHUNK rows of B: the ranks ``[k0, k1)`` to multiply; B is zero outside them
    used: tuple[tuple[int, int], ...]
    #: the audio rows' ``scale`` (audio strength * alpha / rank); None = ``scale`` on every row
    audio_scale: float | None = None


# --------------------------------------------------------------------------- #
# the file
# --------------------------------------------------------------------------- #

def _header(path):
    p = Path(str(path or ""))
    if not str(path or "").strip() or not p.is_file():
        raise ValueError(f"LoRA のファイルがありません（{path}）")
    try:
        return sft_quant_format.read_header(p)
    except (sft_quant_format.QuantFormatError, OSError) as exc:
        raise ValueError(f"LoRA のファイルを読めません（{p.name}）: {exc}") from exc


def _key_map(header) -> h3_lora_format.H3LoraKeyMap:
    t = header.tensors
    return h3_lora_format.map_lora_keys(
        t, {k: v.shape for k, v in t.items()}, {k: v.dtype for k, v in t.items()}
    )


def inspect_lora_file(path) -> h3_lora_format.H3LoraKeyMap:
    """The key map of ``path`` from its header only; a missing / unreadable file is a Japanese ValueError."""
    return _key_map(_header(path))


def load_lora_file(path) -> H3LoraFile:
    """Read the A / B (and alpha) tensors of every mapped pair (CPU, the file's dtype).

    A pair whose A or B is not BF16 / F16 / F32, or whose alpha is not a
    one-element BF16 / F16 / F32 tensor, is skipped and recorded (owner ruling 2:
    an odd file still runs). Shapes are checked against the model by ``attach``.
    """
    from engine.sft_quant.sft_reader import read_tensors  # noqa: PLC0415

    header = _header(path)
    kmap = _key_map(header)
    info = header.tensors
    out = H3LoraFile(name=Path(str(path)).name, layout=kmap.layout, dtype="")
    if kmap.unmapped:
        out.skipped.append({
            "module": "(unmapped keys)",
            "reason": f"{len(kmap.unmapped)} key(s) outside the H3 targets or without a partner, e.g. {kmap.unmapped[0]}",
        })
    wanted: dict[str, h3_lora_format.LoraPairKeys] = {}
    for module, keys in kmap.pairs.items():
        bad = [info[k].dtype for k in (keys.a, keys.b) if info[k].dtype not in _TORCH_DTYPES]
        if bad:
            out.skipped.append({"module": module, "reason": f"dtype {bad[0]} (BF16 / F16 / F32 only)"})
            continue
        if keys.alpha is not None:
            a_info = info[keys.alpha]
            numel = 1
            for d in a_info.shape:
                numel *= d
            if a_info.dtype not in _TORCH_DTYPES or numel != 1:
                out.skipped.append({
                    "module": module,
                    "reason": f"alpha {a_info.dtype}{list(a_info.shape)} is not a one-element float",
                })
                continue
        wanted[module] = keys
    names = [k for keys in wanted.values() for k in (keys.a, keys.b, keys.alpha) if k is not None]
    tensors = dict(read_tensors(str(path), names, header=header))
    dtypes: set[str] = set()
    for module, keys in wanted.items():
        a, b = tensors[keys.a], tensors[keys.b]
        rank = int(a.shape[0]) if a.dim() >= 1 else 0
        if keys.alpha is not None and rank > 0:
            scale = float(tensors[keys.alpha].float().reshape(-1)[0].item()) / rank
        else:
            scale = 1.0
        out.modules[module] = (a, b, scale)
        dtypes |= {info[keys.a].dtype, info[keys.b].dtype}
    out.dtype = "+".join(sorted(dtypes))
    return out


# --------------------------------------------------------------------------- #
# attach / detach
# --------------------------------------------------------------------------- #

def _hook(module, args, out):
    return apply(module, args[0], out)


def _used_ranks(b: torch.Tensor, col: int) -> tuple[tuple[int, int], ...]:
    """``_Spec.used``: first to last non-zero rank per ``col`` rows; all-zero rows get every rank (no empty matmul)."""
    used = []
    for c0 in range(0, b.shape[0], col):
        ks = (b[c0:c0 + col] != 0).any(dim=0).nonzero()
        used.append((int(ks[0]), int(ks[-1]) + 1) if len(ks) else (0, b.shape[1]))
    return tuple(used)


def attach(dit: nn.Module, files) -> list[dict]:
    """Attach every ``(H3LoraFile, strength)`` or ``(H3LoraFile, strength, audio_strength)`` to
    ``dit``; returns one report per file.

    ``audio_strength`` None (or absent) or equal to ``strength`` = one strength for every row.
    A pair whose strength is 0 on every row of its module is not attached (as without LoRA).
    A pair whose module is not in the model, is not an ``H3QuantLinear`` (int8 / fp8 / w4a8) /
    ``nn.Linear``, or whose shapes are not ``A [r, in]`` / ``B [out, r]`` is
    skipped and recorded. Buffers keep the file's dtype and device (CPU).
    """
    reports = []
    for lora_file, strength, *rest in files:
        audio_strength = rest[0] if rest else None
        split = audio_strength is not None and float(audio_strength) != float(strength)
        report = {
            "name": lora_file.name,
            "strength": float(strength),
            "layout": lora_file.layout,
            "dtype": lora_file.dtype,
            "pairs_applied": 0,
            "skipped": list(lora_file.skipped),
        }
        if audio_strength is not None:
            report["audio_strength"] = float(audio_strength)
        for module_name, (a, b, alpha_scale) in lora_file.modules.items():
            try:
                module = dit.get_submodule(module_name)
            except AttributeError:
                report["skipped"].append({"module": module_name, "reason": "not in this model"})
                continue
            if not isinstance(module, (H3QuantLinear, nn.Linear)):
                report["skipped"].append({"module": module_name, "reason": f"not a Linear ({type(module).__name__})"})
                continue
            r = int(a.shape[0]) if a.dim() == 2 else -1
            if (b.dim() != 2 or r < 1
                    or tuple(a.shape) != (r, int(module.in_features))
                    or tuple(b.shape) != (int(module.out_features), r)):
                report["skipped"].append({
                    "module": module_name,
                    "reason": (
                        f"shape A {list(a.shape)} / B {list(b.shape)} does not fit "
                        f"in {module.in_features} -> out {module.out_features}"
                    ),
                })
                continue
            in_block = module_name.startswith("blocks.")
            audio_scale = float(audio_strength) * float(alpha_scale) if split and in_block else None
            if float(strength) == 0.0 and not audio_scale:
                continue
            if audio_scale is not None:
                module.__dict__[_ROWS] = dit.__dict__.setdefault(_ROWS, LoraRows())
            specs = getattr(module, _SPECS, None)
            if specs is None:
                specs = []
                setattr(module, _SPECS, specs)
                setattr(module, _HOOK, module.register_forward_hook(_hook))
            col = int(_C.LORA_COL_CHUNK)
            if in_block:
                used = _used_ranks(b, col)
            else:   # token_refiner: few rows, where fewer ranks can change the last bits of the matmul
                used = ((0, r),) * len(range(0, b.shape[0], col))
            k = len(specs)
            spec = _Spec(k=k, a=f"_lora_A_{k}", b=f"_lora_B_{k}",
                         scale=float(strength) * float(alpha_scale), dtype_a=a.dtype, dtype_b=b.dtype, rank=r,
                         used=used, audio_scale=audio_scale)
            module.register_buffer(spec.a, a, persistent=False)
            module.register_buffer(spec.b, b, persistent=False)
            specs.append(spec)
            report["pairs_applied"] += 1
        reports.append(report)
    return reports


def detach(dit: nn.Module) -> int:
    """Remove every LoRA buffer, spec list and hook from ``dit``; returns the modules cleaned.

    Idempotent; works on meta / CPU / GPU tensors alike (only Python state is
    touched). Must run AFTER the block swap prefetch teardown (see the module
    docstring).
    """
    cleaned = 0
    for module in dit.modules():
        module.__dict__.pop(_ROWS, None)
        specs = module.__dict__.get(_SPECS)
        if specs is None:
            continue
        for spec in specs:
            for name in (spec.a, spec.b):
                if name in module._buffers:
                    delattr(module, name)
        handle = module.__dict__.get(_HOOK)
        if handle is not None:
            handle.remove()
            del module.__dict__[_HOOK]
        del module.__dict__[_SPECS]
        cleaned += 1
    return cleaned


# --------------------------------------------------------------------------- #
# the maths
# --------------------------------------------------------------------------- #

def _buffer(module, name: str, dtype: torch.dtype) -> torch.Tensor:
    """The buffer ``name``, looked up by name at every call (block swap rebinds it)."""
    t = getattr(module, name)
    if t.dtype != dtype:
        raise RuntimeError(f"LoRA buffer {name} is {t.dtype}, attached as {dtype}")
    return t


def _scaled(xa: torch.Tensor, spec: _Spec, rows: LoraRows | None, r0: int) -> torch.Tensor:
    """``xa`` (``x[r0:...] @ A^T`` of a module) times the spec's strength, in place: ``audio_scale`` on the
    audio rows when the spec has one, ``scale`` on the others."""
    if spec.audio_scale is None:
        return xa.mul_(spec.scale)
    at = rows.first + r0
    a0, a1 = (min(max(r - at, 0), xa.shape[0]) for r in (rows.audio.start, rows.audio.stop))
    xa[:a0].mul_(spec.scale)
    xa[a0:a1].mul_(spec.audio_scale)
    xa[a1:].mul_(spec.scale)
    return xa


def xa_for(module, x: torch.Tensor):
    """``[s_k * (f32(x) @ A_k^T)]`` per spec (``[M, r_k]`` float32), or None without LoRA.

    Row chunks as in :func:`apply`, so the vram16 path hands ``apply`` the same
    numbers the off path computes inside it.
    """
    specs = getattr(module, _SPECS, None)
    if not specs:
        return None
    from engine_h3.lowvram import row_chunks  # noqa: PLC0415 -- lowvram imports this module

    x2d = x.reshape(-1, x.shape[-1])
    m = x2d.shape[0]
    chunks = row_chunks(m, _C.VRAM16_ROW_CHUNK)
    rows = module.__dict__.get(_ROWS)
    out = []
    for spec in specs:
        a = _buffer(module, spec.a, spec.dtype_a).float()
        xa = torch.empty((m, spec.rank), dtype=torch.float32, device=x2d.device)
        for r0, r1 in chunks:
            xa[r0:r1] = _scaled(torch.mm(x2d[r0:r1].float(), a.t()), spec, rows, r0)
        out.append(xa)
    return out


def apply(module, x: torch.Tensor, out: torch.Tensor, n0: int = 0, n1: int | None = None, xa=None) -> torch.Tensor:
    """Add the LoRA of ``module`` to ``out`` in place and return it.

    ``out`` holds output features ``[n0, n1)`` (``forward_rows``) or all of them;
    ``xa``: :func:`xa_for`'s result for this ``x`` (VRAM 16GB mode), else it is
    computed here; the row count comes from ``xa`` when given, so
    the quantized Linear's ``forward_rows_q`` passes ``x=None`` and always passes ``xa``.
    Each column chunk multiplies the ranks in ``_Spec.used`` only, or every rank
    when ``n0`` is not a multiple of ``LORA_COL_CHUNK`` (the chunks then straddle
    the ones ``used`` describes). Every matmul operand is float32; the f32 sum is
    added into the bf16 ``out`` once per element (the in-place add computes in f32
    and rounds once).
    """
    from engine_h3.lowvram import row_chunks  # noqa: PLC0415 -- lowvram imports this module

    specs = getattr(module, _SPECS)
    x2d = None if xa is not None else x.reshape(-1, x.shape[-1])
    m = xa[0].shape[0] if xa is not None else x2d.shape[0]
    out2d = out.view(-1, out.shape[-1])
    if n1 is None:
        n1 = n0 + out2d.shape[1]
    if out2d.shape[1] != n1 - n0 or out2d.shape[0] != m:
        raise RuntimeError(f"LoRA: output {list(out2d.shape)} does not match rows {m} x [{n0}, {n1})")
    col = int(_C.LORA_COL_CHUNK)
    a_s = None if xa is not None else [_buffer(module, s.a, s.dtype_a).float() for s in specs]
    b_s = [_buffer(module, s.b, s.dtype_b)[n0:n1].float() for s in specs]
    rows = module.__dict__.get(_ROWS)
    used = [[s.used[c0 // col] if n0 % col == 0 else (0, s.rank) for s in specs] for c0 in range(n0, n1, col)]
    for r0, r1 in row_chunks(m, _C.VRAM16_ROW_CHUNK):
        if xa is not None:
            xs = [t[r0:r1] for t in xa]
        else:
            xr = x2d[r0:r1].float()
            xs = [_scaled(torch.mm(xr, a.t()), s, rows, r0) for a, s in zip(a_s, specs)]
        for c0, ks in zip(range(n0, n1, col), used):
            c1 = min(c0 + col, n1)
            terms = [(t[:, k0:k1], b[c0 - n0:c1 - n0, k0:k1].t()) for t, b, (k0, k1) in zip(xs, b_s, ks)]
            delta = torch.mm(*terms[0])
            for t, bt in terms[1:]:
                delta.addmm_(t, bt)
            out2d[r0:r1, c0 - n0:c1 - n0].add_(delta)
    return out

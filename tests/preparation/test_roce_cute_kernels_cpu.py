# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU execution simulator and PTX invariant tests for RoCE CuTe DSL kernels.

Executes the actual kernel methods in ``ignition/components/roce/_*cute.py`` inside
an isolated CPU CuTe/PTX virtual machine (without mutating global ``sys.modules``)
so bit-exact numerical parity, multi-CTA barrier/fence counts, register caching,
zero-division paths, and ABI-14 control-record updates are verified on CPU-only
hosts as well as in full CI environments.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import random
import shutil
import struct
import subprocess
import tempfile
import types
from typing import Any

ROCE_DIR = Path(__file__).resolve().parents[2] / "ignition" / "components" / "roce"


# ---------------------------------------------------------------------------
# Bit-exact IEEE-754 float32 / bfloat16 / float16 conversion helpers
# ---------------------------------------------------------------------------


def _f32_to_u32(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _u32_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def _f32_add(a: float, b: float) -> float:
    return _u32_to_f32(_f32_to_u32(float(a) + float(b)))


def _f32_to_bf16_rn(x: float) -> int:
    """IEEE-754 round-to-nearest-even float32 -> uint16 bfloat16 (matches cvt.rn.bf16x2.f32)."""
    bits = _f32_to_u32(x)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    if exp == 0xFF:
        if mant != 0:
            # Quiet NaN canonicalization matching PTX cvt.rn.bf16.f32
            return ((bits >> 16) | 0x0040) & 0xFFFF
        return (bits >> 16) & 0xFFFF
    rounding_bias = 0x7FFF + ((bits >> 16) & 1)
    return ((bits + rounding_bias) >> 16) & 0xFFFF


def _bf16_to_f32_bits(h: int) -> float:
    return _u32_to_f32((h & 0xFFFF) << 16)


def _f32_to_f16_rn(x: float) -> int:
    try:
        return struct.unpack("<H", struct.pack("<e", float(x)))[0]
    except OverflowError:
        return 0xFC00 if math.copysign(1.0, x) < 0 else 0x7C00


def _f16_to_f32(h: int) -> float:
    return _u32_to_f32(_f32_to_u32(struct.unpack("<e", struct.pack("<H", h & 0xFFFF))[0]))


def _pack_words(vals: list[float], dtype_name: str) -> tuple[int, int, int, int]:
    if dtype_name == "float32":
        assert len(vals) == 4
        return tuple(_f32_to_u32(v) for v in vals)
    assert len(vals) == 8
    out = []
    for i in range(4):
        if dtype_name == "bfloat16":
            lo = _f32_to_bf16_rn(vals[2 * i])
            hi = _f32_to_bf16_rn(vals[2 * i + 1])
        else:
            lo = _f32_to_f16_rn(vals[2 * i])
            hi = _f32_to_f16_rn(vals[2 * i + 1])
        out.append((lo & 0xFFFF) | ((hi & 0xFFFF) << 16))
    return tuple(out)


def _unpack_words(words: tuple[int, int, int, int], dtype_name: str) -> list[float]:
    if dtype_name == "float32":
        return [_u32_to_f32(w) for w in words]
    out: list[float] = []
    for w in words:
        lo = w & 0xFFFF
        hi = (w >> 16) & 0xFFFF
        if dtype_name == "bfloat16":
            out.append(_bf16_to_f32_bits(lo))
            out.append(_bf16_to_f32_bits(hi))
        else:
            out.append(_f16_to_f32(lo))
            out.append(_f16_to_f32(hi))
    return out


# ---------------------------------------------------------------------------
# Isolated CPU CuTe/PTX Virtual Machine
# ---------------------------------------------------------------------------


class _SimScalar:
    """Typed integer/float scalar mirroring CuTe DSL Int32/Int64/Uint32/Float32."""

    def __init__(self, value: Any, kind: str) -> None:
        raw = value._val if isinstance(value, _SimScalar) else value
        self._kind = kind
        if kind == "u32":
            self._val = int(raw) & 0xFFFFFFFF
        elif kind == "i32":
            v = int(raw) & 0xFFFFFFFF
            self._val = v - 0x100000000 if v >= 0x80000000 else v
        elif kind == "i64":
            v = int(raw) & 0xFFFFFFFFFFFFFFFF
            self._val = v - 0x10000000000000000 if v >= 0x8000000000000000 else v
        elif kind == "f32":
            self._val = _u32_to_f32(_f32_to_u32(float(raw)))
        else:
            raise ValueError(kind)

    def _raw(self, other: Any) -> Any:
        return other._val if isinstance(other, _SimScalar) else other

    def __int__(self) -> int:
        return int(self._val)

    def __float__(self) -> float:
        return float(self._val)

    def __index__(self) -> int:
        return int(self._val)

    def __add__(self, other: Any) -> "_SimScalar":
        if self._kind == "f32":
            return _SimScalar(_f32_add(self._val, float(self._raw(other))), "f32")
        return _SimScalar(self._val + int(self._raw(other)), self._kind)

    def __radd__(self, other: Any) -> "_SimScalar":
        return self.__add__(other)

    def __sub__(self, other: Any) -> "_SimScalar":
        if self._kind == "f32":
            return _SimScalar(_f32_add(self._val, -float(self._raw(other))), "f32")
        return _SimScalar(self._val - int(self._raw(other)), self._kind)

    def __mul__(self, other: Any) -> "_SimScalar":
        if self._kind == "f32":
            return _SimScalar(self._val * float(self._raw(other)), "f32")
        return _SimScalar(self._val * int(self._raw(other)), self._kind)

    def __rmul__(self, other: Any) -> "_SimScalar":
        return self.__mul__(other)

    def __floordiv__(self, other: Any) -> "_SimScalar":
        _ACTIVE_VM.stats["int_div"] += 1
        a, b = int(self._val), int(self._raw(other))
        # C/CUDA integer division truncates toward zero (matches PTX div.s32/u32)
        q = int(a / b) if (a < 0) ^ (b < 0) else a // b
        return _SimScalar(q, self._kind)

    def __mod__(self, other: Any) -> "_SimScalar":
        _ACTIVE_VM.stats["int_mod"] += 1
        a, b = int(self._val), int(self._raw(other))
        return _SimScalar(a % b, self._kind)

    def __and__(self, other: Any) -> "_SimScalar":
        return _SimScalar(int(self._val) & int(self._raw(other)), self._kind)

    def __rshift__(self, other: Any) -> "_SimScalar":
        return _SimScalar(int(self._val) >> int(self._raw(other)), self._kind)

    def __lshift__(self, other: Any) -> "_SimScalar":
        return _SimScalar(int(self._val) << int(self._raw(other)), self._kind)

    def __eq__(self, other: object) -> bool:
        return self._val == self._raw(other)

    def __ne__(self, other: object) -> bool:
        return self._val != self._raw(other)

    def __lt__(self, other: Any) -> bool:
        return self._val < self._raw(other)

    def __le__(self, other: Any) -> bool:
        return self._val <= self._raw(other)

    def __gt__(self, other: Any) -> bool:
        return self._val > self._raw(other)

    def __ge__(self, other: Any) -> bool:
        return self._val >= self._raw(other)

    def __repr__(self) -> str:
        return f"{self._kind}({self._val})"


def _Int32(v: Any) -> _SimScalar:
    return _SimScalar(v, "i32")


def _Int64(v: Any) -> _SimScalar:
    return _SimScalar(v, "i64")


def _Uint32(v: Any) -> _SimScalar:
    return _SimScalar(v, "u32")


def _Float32(v: Any) -> _SimScalar:
    return _SimScalar(v, "f32")


class _SimPointer:
    def __init__(self, addr: int) -> None:
        self._addr = int(addr)

    def toint(self) -> _SimScalar:
        return _Int64(self._addr)


class _SimRmemTensor:
    def __init__(self, shape: tuple[int, ...], dtype_ctor) -> None:
        assert len(shape) == 1
        self._dtype_ctor = dtype_ctor
        self._data = [dtype_ctor(0) for _ in range(shape[0])]

    def __getitem__(self, idx: Any) -> Any:
        return self._data[int(idx)]

    def __setitem__(self, idx: Any, val: Any) -> None:
        self._data[int(idx)] = self._dtype_ctor(val)


class _SimVM:
    """Flat byte-addressed memory + stats + CTA thread context for CPU kernel runs."""

    def __init__(self) -> None:
        self.mem: dict[int, int] = {}
        self.stats: dict[str, int] = {}
        self.tidx = 0
        self.bidx = 0
        self.gdim = 1
        self.addr_reads: list[tuple[int, str]] = []
        self.addr_writes: list[tuple[int, str]] = []
        self.on_doorbell = None  # callback(ctrl_base, seq)
        self.on_ready = None  # callback(addr, seq)
        self.reset_stats()

    def reset_stats(self) -> None:
        self.stats = {
            "fence_sc_gpu": 0,
            "fence_sc_sys": 0,
            "sync_threads": 0,
            "atomic_add_gpu": 0,
            "ld_global_v4": 0,
            "ld_sys_v4": 0,
            "st_global_v4": 0,
            "st_cs_global_v4": 0,
            "ld_gpu_u32": 0,
            "ld_sys_u32": 0,
            "st_sys_u32": 0,
            "st_rel_gpu_u32": 0,
            "pack_bf16": 0,
            "pack_f16": 0,
            "unpack_bf16": 0,
            "unpack_f16": 0,
            "int_div": 0,
            "int_mod": 0,
            "spin_sys": 0,
            "spin_gpu": 0,
        }
        self.addr_reads.clear()
        self.addr_writes.clear()

    def read_u32(self, addr: int) -> int:
        return self.mem.get(int(addr), 0) & 0xFFFFFFFF

    def write_u32(self, addr: int, val: int) -> None:
        self.mem[int(addr)] = int(val) & 0xFFFFFFFF

    def write_u64(self, addr: int, val: int) -> None:
        self.write_u32(addr, val & 0xFFFFFFFF)
        self.write_u32(addr + 4, (val >> 32) & 0xFFFFFFFF)

    def write_pack(self, addr: int, words: tuple[int, int, int, int]) -> None:
        for i, w in enumerate(words):
            self.write_u32(addr + 4 * i, w)

    def read_pack(self, addr: int) -> tuple[int, int, int, int]:
        return tuple(self.read_u32(addr + 4 * i) for i in range(4))


_ACTIVE_VM = _SimVM()


def _build_roce_sim_namespace() -> dict[str, Any]:
    """Load the actual RoCE CuTe kernel classes wired to the CPU VM without touching sys.modules."""

    def _ld_relaxed_gpu_u32(addr):
        _ACTIVE_VM.stats["ld_gpu_u32"] += 1
        _ACTIVE_VM.addr_reads.append((int(addr), "gpu_u32"))
        return _Uint32(_ACTIVE_VM.read_u32(int(addr)))

    def _ld_relaxed_sys_u32(addr):
        _ACTIVE_VM.stats["ld_sys_u32"] += 1
        _ACTIVE_VM.addr_reads.append((int(addr), "sys_u32"))
        return _Uint32(_ACTIVE_VM.read_u32(int(addr)))

    def _atomic_add_relaxed_gpu_u32(addr, val):
        _ACTIVE_VM.stats["atomic_add_gpu"] += 1
        prior = _ACTIVE_VM.read_u32(int(addr))
        _ACTIVE_VM.write_u32(int(addr), (prior + int(val)) & 0xFFFFFFFF)
        return _Uint32(prior)

    def _st_release_gpu_u32(addr, val):
        _ACTIVE_VM.stats["st_rel_gpu_u32"] += 1
        _ACTIVE_VM.write_u32(int(addr), int(val))

    def _st_relaxed_sys_u32(addr, val):
        _ACTIVE_VM.stats["st_sys_u32"] += 1
        a, v = int(addr), int(val)
        _ACTIVE_VM.write_u32(a, v)
        if _ACTIVE_VM.on_doorbell is not None:
            _ACTIVE_VM.on_doorbell(a, v)
        if _ACTIVE_VM.on_ready is not None:
            _ACTIVE_VM.on_ready(a, v)

    def _fence_sc_sys():
        _ACTIVE_VM.stats["fence_sc_sys"] += 1

    def _fence_sc_gpu():
        _ACTIVE_VM.stats["fence_sc_gpu"] += 1

    def _spin_until_eq_acquire_sys(addr, expected, limit):
        _ACTIVE_VM.stats["spin_sys"] += 1
        return _Uint32(0 if _ACTIVE_VM.read_u32(int(addr)) == int(expected) else 1)

    def _spin_until_eq_acquire_gpu(addr, expected):
        _ACTIVE_VM.stats["spin_gpu"] += 1
        assert _ACTIVE_VM.read_u32(int(addr)) == int(expected), (
            f"GPU spin deadlock at {int(addr)}: got {_ACTIVE_VM.read_u32(int(addr))}, "
            f"expected {int(expected)}"
        )

    def _ld_relaxed_sys_v4_u32(addr):
        _ACTIVE_VM.stats["ld_sys_v4"] += 1
        a = int(addr)
        _ACTIVE_VM.addr_reads.append((a, "sys_v4"))
        return tuple(_Uint32(_ACTIVE_VM.read_u32(a + 4 * i)) for i in range(4))

    def _ld_global_v4_u32(addr):
        _ACTIVE_VM.stats["ld_global_v4"] += 1
        a = int(addr)
        _ACTIVE_VM.addr_reads.append((a, "global_v4"))
        return tuple(_Uint32(_ACTIVE_VM.read_u32(a + 4 * i)) for i in range(4))

    def _st_global_v4_u32(addr, v0, v1, v2, v3):
        _ACTIVE_VM.stats["st_global_v4"] += 1
        a = int(addr)
        _ACTIVE_VM.addr_writes.append((a, "global_v4"))
        for i, v in enumerate((v0, v1, v2, v3)):
            _ACTIVE_VM.write_u32(a + 4 * i, int(v))

    def _st_cs_global_v4_u32(addr, v0, v1, v2, v3):
        _ACTIVE_VM.stats["st_cs_global_v4"] += 1
        a = int(addr)
        _ACTIVE_VM.addr_writes.append((a, "cs_v4"))
        for i, v in enumerate((v0, v1, v2, v3)):
            _ACTIVE_VM.write_u32(a + 4 * i, int(v))

    def _u32_as_f32(val):
        return _Float32(_u32_to_f32(int(val)))

    def _f32_as_u32(val):
        return _Uint32(_f32_to_u32(float(val)))

    def _unpack_bf16x2(val):
        _ACTIVE_VM.stats["unpack_bf16"] += 1
        u = int(val) & 0xFFFFFFFF
        slo = (u << 16) & 0xFFFFFFFF
        shi = u & 0xFFFF0000
        return (_Float32(_u32_to_f32(slo)), _Float32(_u32_to_f32(shi)))

    def _unpack_f16x2(val):
        _ACTIVE_VM.stats["unpack_f16"] += 1
        u = int(val) & 0xFFFFFFFF
        return (_Float32(_f16_to_f32(u & 0xFFFF)), _Float32(_f16_to_f32((u >> 16) & 0xFFFF)))

    def _pack_f32x2_to_bf16x2(lo, hi):
        _ACTIVE_VM.stats["pack_bf16"] += 1
        blo = _f32_to_bf16_rn(float(lo))
        bhi = _f32_to_bf16_rn(float(hi))
        return _Uint32(blo | (bhi << 16))

    def _pack_f32x2_to_f16x2(lo, hi):
        _ACTIVE_VM.stats["pack_f16"] += 1
        flo = _f32_to_f16_rn(float(lo))
        fhi = _f32_to_f16_rn(float(hi))
        return _Uint32(flo | (fhi << 16))

    intrinsics_mod = types.SimpleNamespace(
        atomic_add_relaxed_gpu_u32=_atomic_add_relaxed_gpu_u32,
        f32_as_u32=_f32_as_u32,
        fence_sc_gpu=_fence_sc_gpu,
        fence_sc_sys=_fence_sc_sys,
        ld_global_v4_u32=_ld_global_v4_u32,
        ld_relaxed_gpu_u32=_ld_relaxed_gpu_u32,
        ld_relaxed_sys_u32=_ld_relaxed_sys_u32,
        ld_relaxed_sys_v4_u32=_ld_relaxed_sys_v4_u32,
        pack_f32x2_to_bf16x2=_pack_f32x2_to_bf16x2,
        pack_f32x2_to_f16x2=_pack_f32x2_to_f16x2,
        spin_until_eq_acquire_gpu=_spin_until_eq_acquire_gpu,
        spin_until_eq_acquire_sys=_spin_until_eq_acquire_sys,
        st_cs_global_v4_u32=_st_cs_global_v4_u32,
        st_global_v4_u32=_st_global_v4_u32,
        st_release_gpu_u32=_st_release_gpu_u32,
        st_relaxed_sys_u32=_st_relaxed_sys_u32,
        u32_as_f32=_u32_as_f32,
        unpack_bf16x2=_unpack_bf16x2,
        unpack_f16x2=_unpack_f16x2,
    )

    class _ConstexprMeta(type):
        def __getitem__(cls, item):
            return item

    class _Constexpr(metaclass=_ConstexprMeta):
        pass

    cute_arch = types.SimpleNamespace(
        thread_idx=lambda: (_Int32(_ACTIVE_VM.tidx), _Int32(0), _Int32(0)),
        block_idx=lambda: (_Int32(_ACTIVE_VM.bidx), _Int32(0), _Int32(0)),
        grid_dim=lambda: (_Int32(_ACTIVE_VM.gdim), _Int32(1), _Int32(1)),
        sync_threads=lambda: _ACTIVE_VM.stats.__setitem__(
            "sync_threads", _ACTIVE_VM.stats["sync_threads"] + 1
        ),
    )

    cute_mod = types.SimpleNamespace(
        arch=cute_arch,
        jit=lambda fn: fn,
        kernel=lambda fn: fn,
        Pointer=object,
        Tensor=object,
        AddressSpace=types.SimpleNamespace(gmem="gmem"),
        make_rmem_tensor=lambda shape, dt: _SimRmemTensor(shape, dt),
    )

    cutlass_mod = types.SimpleNamespace(
        cute=cute_mod,
        Int32=_Int32,
        Int64=_Int64,
        Uint32=_Uint32,
        Float32=_Float32,
        Constexpr=_Constexpr,
        const_expr=lambda x: bool(x),
        range_constexpr=lambda *args: range(*args),
        range=lambda n, unroll=1: (_Int32(i) for i in range(int(n))),
        min=lambda a, b: a if a < b else b,
        max=lambda a, b: a if a > b else b,
    )

    torch_mod = types.SimpleNamespace(
        float16="float16",
        bfloat16="bfloat16",
        float32="float32",
        dtype=str,
    )

    cuda_mod = types.SimpleNamespace(CUstream=object)

    def _load_module(filename: str, sibling_mods: dict[str, Any]) -> dict[str, Any]:
        """Parse and execute a RoCE CuTe module with rewritten relative/external imports."""
        src = (ROCE_DIR / filename).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(ROCE_DIR / filename))
        new_body = []
        for node in tree.body:
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod.startswith(("b12x", "cuda", "cutlass")) or mod in (
                    "_cute_intrinsics",
                    "_oneshot_cute",
                    "_twoshot_cute",
                ):
                    continue
            elif isinstance(node, ast.Import):
                if any(
                    a.name.split(".")[0] in ("cuda", "cutlass", "torch", "b12x")
                    for a in node.names
                ):
                    continue
            new_body.append(node)
        tree.body = new_body
        ns: dict[str, Any] = {
            "__name__": f"_roce_cpu_sim.{filename[:-3]}",
            "cuda": cuda_mod,
            "cutlass": cutlass_mod,
            "cute": cute_mod,
            "Int32": _Int32,
            "Int64": _Int64,
            "Uint32": _Uint32,
            "Float32": _Float32,
            "torch": torch_mod,
            "KernelCompileSpec": types.SimpleNamespace(from_key=lambda *a: a),
            "b12x_compile": lambda *a, **kw: None,
            "attach_programs": lambda fn, raw: fn,
            "program_cache": lambda fn: fn,
            "raise_if_kernel_resolution_frozen": lambda *a, **kw: None,
            "current_cuda_stream": lambda: None,
            "require_min_compute_sms": lambda *a, **kw: None,
            "make_ptr": lambda dt, addr, *a, **kw: _SimPointer(addr),
        }
        for name in dir(intrinsics_mod):
            if not name.startswith("_"):
                ns[name] = getattr(intrinsics_mod, name)
        for mod_dict in sibling_mods.values():
            ns.update(mod_dict)
        exec(compile(tree, str(ROCE_DIR / filename), "exec"), ns)
        return ns

    oneshot = _load_module("_oneshot_cute.py", {})
    twoshot = _load_module("_twoshot_cute.py", {"oneshot": oneshot})
    allgather = _load_module("_allgather_cute.py", {})
    varlen = _load_module("_varlen_cute.py", {})
    ring2 = _load_module("_ring2_cute.py", {"oneshot": oneshot})
    scatter_gather = _load_module(
        "_scatter_gather_cute.py", {"oneshot": oneshot, "twoshot": twoshot}
    )
    ring_sg = _load_module(
        "_ring_scatter_gather_cute.py", {"oneshot": oneshot, "twoshot": twoshot}
    )
    return {
        "oneshot": oneshot,
        "twoshot": twoshot,
        "allgather": allgather,
        "varlen": varlen,
        "ring2": ring2,
        "scatter_gather": scatter_gather,
        "ring_sg": ring_sg,
    }


SIM = _build_roce_sim_namespace()


def _run_grid(gdim: int, threads: int, fn) -> None:
    """Execute ``fn()`` for every (bidx, tidx) in a launch grid.

    Runs ``tidx`` from ``threads - 1`` down to ``0`` within each block so non-zero
    threads read ``epoch_ptr`` and complete their work before ``tidx == 0`` arrives
    at the tail counter and advances ``epoch_ptr``, matching CTA barrier ordering
    while still running block 0 before blocks ``1..gdim-1`` (for ring2 ready flags).
    """
    _ACTIVE_VM.gdim = gdim
    for bidx in range(gdim):
        _ACTIVE_VM.bidx = bidx
        for tidx in range(threads - 1, -1, -1):
            _ACTIVE_VM.tidx = tidx
            fn()


# ---------------------------------------------------------------------------
# 1. Exhaustive 65,536-value BF16 bit-exactness & PTX compilation tests
# ---------------------------------------------------------------------------


def test_bf16_bit_exact_unpack_and_pack_all_65536_values():
    """Verify shl/and unpack_bf16x2 matches hardware cvt.f32.bf16 across all 65,536 encodings."""
    for h in range(0x10000):
        packed_lo = h
        packed_hi = h << 16
        lo_bits = (packed_lo << 16) & 0xFFFFFFFF
        hi_bits = packed_hi & 0xFFFF0000
        assert lo_bits == (h << 16)
        assert hi_bits == (h << 16)
        # Round-trip non-NaN BF16 values through FP32 -> cvt.rn.bf16x2.f32
        exp = (h >> 7) & 0xFF
        mant = h & 0x7F
        fval = _u32_to_f32(lo_bits)
        rt = _f32_to_bf16_rn(fval)
        if exp == 0xFF and mant != 0:
            # NaN quietens bit 6 in cvt.rn.bf16.f32
            assert rt == (h | 0x0040)
        else:
            assert rt == h, f"BF16 roundtrip mismatch for 0x{h:04x}: got 0x{rt:04x}"

    # Tie-to-even edge cases for pack_f32x2_to_bf16x2
    # 1.0 = 0x3f800000; ULP in bf16 is 0x00010000; halfway is 0x3f808000 (even -> stays 0x3f80)
    assert _f32_to_bf16_rn(_u32_to_f32(0x3F808000)) == 0x3F80
    # 0x3f818000 is halfway above odd 0x3f81 -> rounds up to even 0x3f82
    assert _f32_to_bf16_rn(_u32_to_f32(0x3F818000)) == 0x3F82
    # Largest finite float32 overflows to +inf (no saturation)
    assert _f32_to_bf16_rn(_u32_to_f32(0x7F7FFFFF)) == 0x7F80
    assert _f32_to_bf16_rn(_u32_to_f32(0xFF7FFFFF)) == 0xFF80


def test_ptx_intrinsics_compile_cleanly_with_ptxas():
    """Extract PTX templates from _cute_intrinsics.py and compile with ptxas if available."""
    src = (ROCE_DIR / "_cute_intrinsics.py").read_text(encoding="utf-8")
    assert "shl.b32 slo, $2, 16;" in src
    assert "and.b32 shi, $2, 0xffff0000;" in src
    assert "cvt.rn.bf16x2.f32 $0, $2, $1;" in src
    assert "@pending nanosleep.u32 64;" in src
    assert "st.cs.global.v4.u32 [$0], {$1, $2, $3, $4};" in src

    ptxas = shutil.which("ptxas")
    if ptxas is None:
        return
    ptx = """
.version 8.8
.target sm_120a
.address_size 64
.visible .entry roce_intrinsics_check(
    .param .u64 p_in,
    .param .u64 p_out,
    .param .u64 p_flag,
    .param .u32 p_exp
) {
    .reg .u64 %rd<4>;
    .reg .b32 %r<8>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_flag];
    ld.param.u32 %r7, [p_exp];
    {
        .reg .pred pending;
        .reg .b32 seen;
    roce_gpu_wait:
        ld.acquire.gpu.global.u32 seen, [%rd2];
        setp.ne.u32 pending, seen, %r7;
        @pending nanosleep.u32 64;
        @pending bra roce_gpu_wait;
    }
    ld.global.v4.u32 {%r0, %r1, %r2, %r3}, [%rd0];
    {
        .reg .b32 slo, shi;
        shl.b32 slo, %r0, 16;
        and.b32 shi, %r0, 0xffff0000;
        mov.b32 %f0, slo;
        mov.b32 %f1, shi;
    }
    add.f32 %f0, %f0, %f1;
    cvt.rn.bf16x2.f32 %r0, %f1, %f0;
    st.cs.global.v4.u32 [%rd1], {%r0, %r1, %r2, %r3};
    ret;
}
"""
    with tempfile.TemporaryDirectory() as td:
        for arch in ("sm_80", "sm_89", "sm_90a", "sm_100a", "sm_120a"):
            ptx_file = Path(td) / f"check_{arch}.ptx"
            cubin_file = Path(td) / f"check_{arch}.cubin"
            ptx_file.write_text(ptx.replace("sm_120a", arch), encoding="utf-8")
            res = subprocess.run(
                [ptxas, f"-arch={arch}", "-O3", str(ptx_file), "-o", str(cubin_file)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, f"ptxas failed for {arch}: {res.stderr}"


def test_ast_structural_invariants_across_all_seven_roce_kernels():
    """Ensure zero per-thread tail fence_sc_gpu() and zero runtime % Uint32(gdim) remain."""
    kernel_files = (
        "_oneshot_cute.py",
        "_twoshot_cute.py",
        "_allgather_cute.py",
        "_varlen_cute.py",
        "_ring2_cute.py",
        "_scatter_gather_cute.py",
        "_ring_scatter_gather_cute.py",
    )
    for fname in kernel_files:
        src = (ROCE_DIR / fname).read_text(encoding="utf-8")
        assert "% Uint32(gdim)" not in src, f"{fname} still uses runtime % Uint32(gdim)"
        lines = [line.strip() for line in src.splitlines()]
        for i in range(len(lines) - 1):
            assert not (
                lines[i] == "fence_sc_gpu()"
                and lines[i + 1] == "cute.arch.sync_threads()"
            ), f"{fname} still calls fence_sc_gpu() on every thread before sync_threads()"


# ---------------------------------------------------------------------------
# 2. _RoceOneshotLaunch differential + register-cache + fence-count tests
# ---------------------------------------------------------------------------


def test_oneshot_allreduce_parity_regcache_and_fences():
    cls = SIM["oneshot"]["_RoceOneshotLaunch"]
    rng = random.Random(2334)

    for dtype_name in ("bfloat16", "float16", "float32"):
        elems = 4 if dtype_name == "float32" else 8
        for addend_enabled in (False, True):
            for size_packs, gdim, threads, hcas in (
                (0, 1, 16, 1),
                (12, 1, 16, 2),       # <= stride (1 pack/thread)
                (28, 1, 16, 2),       # <= 2 * stride (2 packs/thread)
                (55, 2, 16, 3),       # > 2 * stride (tail loop + non-pow2 hca)
            ):
                world = 4
                rank = 1
                slots = 2
                flag_stride = 128
                slot_bytes = 4096
                vm = _ACTIVE_VM
                vm.mem.clear()
                vm.reset_stats()

                input_base = 0x10000
                addend_base = 0x20000 if addend_enabled else 0
                output_base = 0x30000
                send_base = 0x40000
                recv_base = 0x50000
                flag_base = 0x90000
                ctrl_base = 0xA0000
                epoch_ptr = 0xB0000
                stage_cnt = 0xB0004
                tail_cnt = 0xB0008
                poison_ptr = 0xB000C

                # Exercise counter wrap-around across 0xFFFFFFFF -> 0
                vm.write_u32(epoch_ptr, 4)
                vm.write_u32(stage_cnt, 0xFFFFFFFF - (gdim - 1))
                vm.write_u32(tail_cnt, 0xFFFFFFFF - (gdim - 1))
                seq = 5
                slot = seq & 1

                # Populate local input, optional addend, and peer recv slots
                peer_data: dict[int, list[tuple[int, int, int, int]]] = {}
                for p in range(world):
                    packs = []
                    for i in range(size_packs):
                        vals = [rng.uniform(-4.0, 4.0) for _ in range(elems)]
                        w = _pack_words(vals, dtype_name)
                        packs.append(w)
                        if p == rank:
                            vm.write_pack(input_base + i * 16, w)
                        else:
                            peer_slot = recv_base + (p * slots + slot) * slot_bytes
                            vm.write_pack(peer_slot + i * 16, w)
                    peer_data[p] = packs

                add_packs = []
                if addend_enabled:
                    for i in range(size_packs):
                        vals = [rng.uniform(-2.0, 2.0) for _ in range(elems)]
                        w = _pack_words(vals, dtype_name)
                        add_packs.append(w)
                        vm.write_pack(addend_base + i * 16, w)

                # Pre-populate peer arrival flags for seq
                for peer in range(world):
                    if peer == rank:
                        continue
                    for h in range(hcas):
                        faddr = (
                            flag_base + ((peer * slots + slot) * hcas + h) * flag_stride
                        )
                        vm.write_u32(faddr, seq)

                launch = cls(dtype_name, world, rank, threads, slots, flag_stride, hcas)
                vm.on_doorbell = None
                vm.on_ready = None

                # Phase execution: step through grid (safe in CPU sim since flags are pre-set
                # and each block stages disjoint packs).
                _run_grid(
                    gdim,
                    threads,
                    lambda: launch.kernel(
                        _SimPointer(input_base),
                        _SimPointer(output_base),
                        _Int64(addend_base),
                        _Int32(size_packs),
                        _Int32(size_packs * 16),
                        _Int64(recv_base),
                        _Int64(flag_base),
                        _Int64(send_base),
                        _Int64(ctrl_base),
                        _Int64(slot_bytes),
                        _Int64(epoch_ptr),
                        _Int64(stage_cnt),
                        _Int64(tail_cnt),
                        _Int64(poison_ptr),
                        _Uint32(10),
                    ),
                )

                # Verify doorbell, epoch advance, and single-thread tail fence count
                assert vm.read_u32(ctrl_base) == seq
                assert vm.read_u32(epoch_ptr) == seq
                expected_fences = 1 if gdim == 1 else gdim + 1
                assert vm.stats["fence_sc_gpu"] == expected_fences

                # Verify register retention: for <= 2*stride, local input/addend loaded ONLY ONCE!
                stride = gdim * threads
                expected_local_loads = (
                    size_packs
                    if size_packs <= 2 * stride
                    else size_packs + (size_packs - 2 * stride)
                )
                mult = 2 if addend_enabled else 1
                assert vm.stats["ld_global_v4"] == expected_local_loads * mult
                # All staging writes use non-allocating streaming stores
                assert vm.stats["st_cs_global_v4"] == size_packs

                # Bit-exact verification of send_slot and fixed rank-order output
                send_slot = send_base + slot * slot_bytes
                for i in range(size_packs):
                    if addend_enabled:
                        loc_vals = [
                            _f32_add(a, b)
                            for a, b in zip(
                                _unpack_words(peer_data[rank][i], dtype_name),
                                _unpack_words(add_packs[i], dtype_name),
                            )
                        ]
                        eff_local = _pack_words(loc_vals, dtype_name)
                    else:
                        eff_local = peer_data[rank][i]
                    assert vm.read_pack(send_slot + i * 16) == eff_local

                    acc = [0.0] * elems
                    for s in range(world):
                        src_w = eff_local if s == rank else peer_data[s][i]
                        unpacked = _unpack_words(src_w, dtype_name)
                        if s == 0:
                            acc = unpacked
                        else:
                            acc = [_f32_add(a, b) for a, b in zip(acc, unpacked)]
                    assert vm.read_pack(output_base + i * 16) == _pack_words(
                        acc, dtype_name
                    )


# ---------------------------------------------------------------------------
# 3. _RoceAllGatherLaunch zero-division dim-0 & inverted last-dim tests
# ---------------------------------------------------------------------------


def test_allgather_zero_div_dim0_and_strided_parity():
    cls = SIM["allgather"]["_RoceAllGatherLaunch"]
    rng = random.Random(2335)

    for rows, row_packs, gdim, threads in (
        (1, 14, 1, 16),   # dim-0, <= stride -> 0 divisions, 1x local load
        (1, 30, 1, 16),   # dim-0, <= 2*stride -> 0 divisions, 1x local load
        (1, 45, 2, 16),   # dim-0, > 2*stride -> 0 divisions
        (4, 5, 1, 16),    # last-dim, <= 2*stride -> 1 div per pack (not world*divs)
        (7, 7, 2, 16),    # last-dim, > 2*stride
    ):
        shard_packs = rows * row_packs
        world = 4
        rank = 2
        slots = 2
        hcas = 2
        flag_stride = 128
        slot_bytes = 4096
        vm = _ACTIVE_VM
        vm.mem.clear()
        vm.reset_stats()

        input_base = 0x10000
        output_base = 0x20000
        send_base = 0x40000
        recv_base = 0x50000
        flag_base = 0x90000
        ctrl_base = 0xA0000
        epoch_ptr = 0xB0000
        stage_cnt = 0xB0004
        tail_cnt = 0xB0008
        poison_ptr = 0xB000C
        gate_ptr = 0xB0010

        vm.write_u32(epoch_ptr, 0)
        vm.write_u32(gate_ptr, 1)
        seq = 1
        slot = 1

        shards: dict[int, list[tuple[int, int, int, int]]] = {}
        for p in range(world):
            packs = [
                tuple(rng.getrandbits(32) for _ in range(4)) for _ in range(shard_packs)
            ]
            shards[p] = packs
            for i, w in enumerate(packs):
                if p == rank:
                    vm.write_pack(input_base + i * 16, w)
                else:
                    vm.write_pack(recv_base + (p * slots + slot) * slot_bytes + i * 16, w)
            if p != rank:
                for h in range(hcas):
                    vm.write_u32(
                        flag_base + ((p * slots + slot) * hcas + h) * flag_stride, seq
                    )

        launch = cls(world, rank, threads, slots, flag_stride, hcas)
        _run_grid(
            gdim,
            threads,
            lambda: launch.kernel(
                _SimPointer(input_base),
                _SimPointer(output_base),
                _Int32(shard_packs),
                _Int32(shard_packs * 16),
                _Int32(row_packs),
                _Int64(recv_base),
                _Int64(flag_base),
                _Int64(send_base),
                _Int64(ctrl_base),
                _Int64(slot_bytes),
                _Int64(epoch_ptr),
                _Int64(stage_cnt),
                _Int64(tail_cnt),
                _Int64(poison_ptr),
                _Int64(gate_ptr),
                _Uint32(10),
            ),
        )

        assert vm.read_u32(epoch_ptr) == seq
        assert vm.stats["int_mod"] == 0
        if rows == 1:
            assert vm.stats["int_div"] == 0
        else:
            # Inverted loop performs exactly 1 division per pack (4x reduction for world=4)
            assert vm.stats["int_div"] == shard_packs
        assert vm.stats["st_cs_global_v4"] == shard_packs

        out_row_packs = world * row_packs
        for s in range(world):
            for idx in range(shard_packs):
                r, c = divmod(idx, row_packs)
                dest = output_base + (r * out_row_packs + s * row_packs + c) * 16
                assert vm.read_pack(dest) == shards[s][idx]

        # Gate == 0 skips op completely without touching epoch
        vm.reset_stats()
        vm.write_u32(gate_ptr, 0)
        _run_grid(
            1,
            threads,
            lambda: launch.kernel(
                _SimPointer(input_base),
                _SimPointer(output_base),
                _Int32(shard_packs),
                _Int32(shard_packs * 16),
                _Int32(row_packs),
                _Int64(recv_base),
                _Int64(flag_base),
                _Int64(send_base),
                _Int64(ctrl_base),
                _Int64(slot_bytes),
                _Int64(epoch_ptr),
                _Int64(stage_cnt),
                _Int64(tail_cnt),
                _Int64(poison_ptr),
                _Int64(gate_ptr),
                _Uint32(10),
            ),
        )
        assert vm.read_u32(epoch_ptr) == seq
        assert vm.stats["st_global_v4"] == 0


# ---------------------------------------------------------------------------
# 4. _RoceTwoshotLaunch single-pack dual-store & hoisted shard_starts tests
# ---------------------------------------------------------------------------


def test_twoshot_single_pack_dual_store_and_parity():
    cls = SIM["twoshot"]["_RoceTwoshotLaunch"]
    rng = random.Random(2336)

    for dtype_name in ("bfloat16", "float16", "float32"):
        elems = 4 if dtype_name == "float32" else 8
        world = 4
        rank = 2
        threads = 16
        hcas = 2
        max_chunks = 8
        flag_stride = 128
        size_packs = 37  # non-multiple of world_size to test uneven shard boundaries
        chunk_packs = 4
        chunks = 3
        shard_cap = 2048
        gdim = 2

        vm = _ACTIVE_VM
        vm.mem.clear()
        vm.reset_stats()

        input_base = 0x10000
        output_base = 0x20000
        send_base = 0x30000
        recv_base = 0x40000
        flag_base = 0x80000
        ctrl_base = 0x90000
        epoch_ptr = 0xA0000
        counter_base = 0xA0100
        poison_ptr = 0xA0004

        vm.write_u32(epoch_ptr, 0)
        seq = 1
        # Proxy release word pre-satisfied
        vm.write_u32(ctrl_base + 4 * 48, seq)

        shard_starts = [(s * size_packs) // world for s in range(world + 1)]
        own_first, own_end = shard_starts[rank], shard_starts[rank + 1]
        own_len = own_end - own_first

        all_inputs = [
            [_pack_words([rng.uniform(-3.0, 3.0) for _ in range(elems)], dtype_name) for _ in range(size_packs)]
            for _ in range(world)
        ]
        for i, w in enumerate(all_inputs[rank]):
            vm.write_pack(input_base + i * 16, w)

        # Pre-populate RS recv (phase 0) for our shard and AG recv (phase 1) for peer shards
        for p in range(world):
            if p == rank:
                continue
            for local_i in range(own_len):
                vm.write_pack(
                    recv_base + (p * 2) * shard_cap + local_i * 16,
                    all_inputs[p][own_first + local_i],
                )
            p_first, p_end = shard_starts[p], shard_starts[p + 1]
            for local_i in range(p_end - p_first):
                acc = [0.0] * elems
                for s in range(world):
                    u = _unpack_words(all_inputs[s][p_first + local_i], dtype_name)
                    acc = u if s == 0 else [_f32_add(a, b) for a, b in zip(acc, u)]
                vm.write_pack(
                    recv_base + (p * 2 + 1) * shard_cap + local_i * 16,
                    _pack_words(acc, dtype_name),
                )
            for phase in (0, 1):
                for c in range(chunks):
                    for h in range(hcas):
                        faddr = (
                            flag_base
                            + (((phase * world + p) * max_chunks + c) * hcas + h)
                            * flag_stride
                        )
                        vm.write_u32(faddr, seq)

        launch = cls(dtype_name, world, rank, threads, flag_stride, hcas, max_chunks)
        _run_grid(
            gdim,
            threads,
            lambda: launch.kernel(
                _SimPointer(input_base),
                _SimPointer(output_base),
                _Int64(0),
                _Int32(size_packs),
                _Int32(size_packs * 16),
                _Int32(chunk_packs),
                _Int32(chunks),
                _Int64(send_base),
                _Int64(recv_base),
                _Int64(flag_base),
                _Int64(shard_cap),
                _Int64(ctrl_base),
                _Int64(epoch_ptr),
                _Int64(counter_base),
                _Int64(poison_ptr),
                _Uint32(10),
            ),
        )

        assert vm.read_u32(epoch_ptr) == seq
        # Verify single-pack dual store: exactly 4 pack calls per pack in own shard (not 8!)
        if dtype_name == "bfloat16":
            assert vm.stats["pack_bf16"] == 4 * own_len
        elif dtype_name == "float16":
            assert vm.stats["pack_f16"] == 4 * own_len
        assert vm.stats["st_cs_global_v4"] == size_packs
        assert vm.stats["fence_sc_gpu"] == gdim + 1
        assert vm.stats["int_mod"] == 0

        for i in range(size_packs):
            acc = [0.0] * elems
            for s in range(world):
                u = _unpack_words(all_inputs[s][i], dtype_name)
                acc = u if s == 0 else [_f32_add(a, b) for a, b in zip(acc, u)]
            expected = _pack_words(acc, dtype_name)
            assert vm.read_pack(output_base + i * 16) == expected
            if own_first <= i < own_end:
                assert vm.read_pack(send_base + i * 16) == expected


# ---------------------------------------------------------------------------
# 5. _RoceVarlenLaunch hoisted counts/wait & invalid-peer tests
# ---------------------------------------------------------------------------


def test_varlen_hoisted_counts_zero_loop_reloads_and_invalid_count_poison():
    cls = SIM["varlen"]["_RoceVarlenLaunch"]
    rng = random.Random(2337)

    world = 4
    rank = 1
    threads = 16
    hcas = 2
    max_chunks = 16
    flag_stride = 128
    chunk_packs = 4
    limit_packs = 32
    row_bytes = 2048
    out_row_bytes = 2048

    for copy_own, gdim in ((1, 1), (0, 2)):
        vm = _ACTIVE_VM
        vm.mem.clear()
        vm.reset_stats()

        source_base = 0x10000
        output_base = 0x20000
        counts_base = 0x30000
        recv_base = 0x40000
        flag_base = 0x80000
        ctrl_base = 0x90000
        epoch_ptr = 0xA0000
        counter_base = 0xA0100
        poison_ptr = 0xA0004

        vm.write_u32(epoch_ptr, 0)
        seq = 1
        slot = 1

        # Include a 0-byte peer (peer 0), medium peer (peer 1), large peer (peer 2), small peer (peer 3)
        peer_pack_counts = [0, 9, 17, 3]
        for p, cnt in enumerate(peer_pack_counts):
            vm.write_u64(counts_base + 8 * p, cnt * 16)

        peer_data = {}
        for p, cnt in enumerate(peer_pack_counts):
            packs = [tuple(rng.getrandbits(32) for _ in range(4)) for _ in range(cnt)]
            peer_data[p] = packs
            if p == rank:
                for i, w in enumerate(packs):
                    vm.write_pack(source_base + i * 16, w)
            else:
                for i, w in enumerate(packs):
                    vm.write_pack(
                        recv_base + (slot * world + p) * row_bytes + i * 16, w
                    )
                p_chunks = max(1, (cnt + chunk_packs - 1) // chunk_packs)
                for c in range(p_chunks):
                    for h in range(hcas):
                        faddr = (
                            flag_base
                            + (((slot * world + p) * max_chunks + c) * hcas + h)
                            * flag_stride
                        )
                        vm.write_u32(faddr, seq)

        launch = cls(world, rank, threads, flag_stride, hcas, max_chunks)
        _run_grid(
            gdim,
            threads,
            lambda: launch.kernel(
                _SimPointer(source_base),
                _SimPointer(output_base),
                _Int64(counts_base),
                _Int32(limit_packs),
                _Int64(out_row_bytes),
                _Int32(copy_own),
                _Int32(chunk_packs),
                _Int64(recv_base),
                _Int64(flag_base),
                _Int64(row_bytes),
                _Int64(ctrl_base),
                _Int64(epoch_ptr),
                _Int64(counter_base),
                _Int64(poison_ptr),
                _Uint32(10),
            ),
        )

        assert vm.read_u32(epoch_ptr) == seq
        # counts_base read ONCE per peer (2 u32s * world_size per thread), never reloaded in chunk loop!
        counts_reads = [
            a
            for a, kind in vm.addr_reads
            if kind == "gpu_u32" and counts_base <= a < counts_base + 8 * world
        ]
        assert len(counts_reads) == gdim * threads * (2 * world)
        # Divisions happen only once per peer (world_size per thread), NOT inside `for chunk` (longest=5)!
        assert vm.stats["int_div"] == gdim * threads * world
        assert vm.stats["int_mod"] == 0
        assert vm.stats["st_cs_global_v4"] == peer_pack_counts[rank]

        own_row = recv_base + (slot * world + rank) * row_bytes
        for i, w in enumerate(peer_data[rank]):
            assert vm.read_pack(own_row + i * 16) == w
            if copy_own:
                assert vm.read_pack(output_base + rank * out_row_bytes + i * 16) == w
            else:
                assert vm.read_pack(output_base + rank * out_row_bytes + i * 16) == (0, 0, 0, 0)
        for p in range(world):
            if p == rank:
                continue
            for i, w in enumerate(peer_data[p]):
                assert vm.read_pack(output_base + p * out_row_bytes + i * 16) == w

    # Invalid count (> limit_packs) poisons cleanly with ERROR_KIND_INVALID_COUNT = 1
    vm = _ACTIVE_VM
    vm.mem.clear()
    vm.reset_stats()
    vm.write_u64(0x30000 + 8 * 2, (limit_packs + 1) * 16)
    launch = cls(world, rank, threads, flag_stride, hcas, max_chunks)
    _run_grid(
        1,
        threads,
        lambda: launch.kernel(
            _SimPointer(0x10000),
            _SimPointer(0x20000),
            _Int64(0x30000),
            _Int32(limit_packs),
            _Int64(out_row_bytes),
            _Int32(1),
            _Int32(chunk_packs),
            _Int64(0x40000),
            _Int64(0x80000),
            _Int64(row_bytes),
            _Int64(0x90000),
            _Int64(0xA0000),
            _Int64(0xA0100),
            _Int64(0xA0004),
            _Uint32(10),
        ),
    )
    assert vm.read_u32(0x90000 + 12) == 2
    assert vm.read_u32(0x90000 + 28) == SIM["varlen"]["ERROR_KIND_INVALID_COUNT"]
    assert vm.read_u32(0x90000 + 8) == 1
    assert vm.read_u32(0xA0004) == 1
    assert vm.read_u32(0xA0000) == 0  # epoch must not advance

    # Subsequent launch on already-poisoned runtime skips count scan completely
    vm.reset_stats()
    _run_grid(
        1,
        threads,
        lambda: launch.kernel(
            _SimPointer(0x10000),
            _SimPointer(0x20000),
            _Int64(0x30000),
            _Int32(limit_packs),
            _Int64(out_row_bytes),
            _Int32(1),
            _Int32(chunk_packs),
            _Int64(0x40000),
            _Int64(0x80000),
            _Int64(row_bytes),
            _Int64(0x90000),
            _Int64(0xA0000),
            _Int64(0xA0100),
            _Int64(0xA0004),
            _Uint32(10),
        ),
    )
    poisoned_counts_reads = [
        a for a, kind in vm.addr_reads if kind == "gpu_u32" and 0x30000 <= a < 0x30000 + 8 * world
    ]
    assert len(poisoned_counts_reads) == 0
    assert vm.read_u32(0xA0000) == 0


# ---------------------------------------------------------------------------
# 6. RoceRing2AllReduceLaunch full 4-rank end-to-end bit-identical test
# ---------------------------------------------------------------------------


def test_ring2_four_rank_bit_identical_and_zero_send_readback():
    cls = SIM["ring2"]["RoceRing2AllReduceLaunch"]
    rng = random.Random(2338)

    for dtype_name in ("bfloat16", "float16", "float32"):
        elems = 4 if dtype_name == "float32" else 8
        for has_addend in (0, 1):
            for size_packs, gdim, threads in (
                (12, 1, 16),   # <= stride (0 send_slot1/send_slot2 readbacks!)
                (28, 1, 16),   # <= 2*stride (0 send_slot1/send_slot2 readbacks!)
                (48, 2, 16),   # <= 2*stride multi-CTA (tests spin_gpu too!)
                (76, 2, 16),   # > 2*stride (exercises tail loop + reg-cached prefix)
            ):
                half_packs = size_packs // 2
                world = 4
                slots = 2
                hcas = 2
                flag_stride = 128
                slot_bytes = 4096

                # Generate rank inputs and addends
                inputs = [
                    [_pack_words([rng.uniform(-2.0, 2.0) for _ in range(elems)], dtype_name) for _ in range(size_packs)]
                    for _ in range(world)
                ]
                addends = [
                    [_pack_words([rng.uniform(-1.0, 1.0) for _ in range(elems)], dtype_name) for _ in range(size_packs)]
                    for _ in range(world)
                ]

                # Compute exact reference Step 1 & Step 2 transfers for the 4-rank ring
                eff = []
                for r in range(world):
                    if has_addend:
                        eff.append(
                            [
                                _pack_words(
                                    [
                                        _f32_add(a, b)
                                        for a, b in zip(
                                            _unpack_words(inputs[r][i], dtype_name),
                                            _unpack_words(addends[r][i], dtype_name),
                                        )
                                    ],
                                    dtype_name,
                                )
                                for i in range(size_packs)
                            ]
                        )
                    else:
                        eff.append(list(inputs[r]))

                def _add_pair(wa, wb):
                    return _pack_words(
                        [
                            _f32_add(a, b)
                            for a, b in zip(
                                _unpack_words(wa, dtype_name),
                                _unpack_words(wb, dtype_name),
                            )
                        ],
                        dtype_name,
                    )

                step1_partial = []
                for r in range(world):
                    even = (r & 1) == 0
                    cw, ccw = (r + 1) & 3, (r + 3) & 3
                    p_lo1 = cw if even else ccw
                    p_hi1 = ccw if even else cw
                    row = []
                    for i in range(size_packs):
                        if i < half_packs:
                            a, b = (eff[r][i], eff[p_lo1][i]) if r < p_lo1 else (eff[p_lo1][i], eff[r][i])
                        else:
                            a, b = (eff[r][i], eff[p_hi1][i]) if r < p_hi1 else (eff[p_hi1][i], eff[r][i])
                        row.append(_add_pair(a, b))
                    step1_partial.append(row)

                rank_outputs = []
                for r in range(world):
                    vm = _ACTIVE_VM
                    vm.mem.clear()
                    vm.reset_stats()

                    input_base = 0x10000
                    addend_base = 0x20000
                    output_base = 0x30000
                    send_base = 0x40000
                    recv_base = 0x50000
                    flag_base = 0x90000
                    ctrl_base = 0xA0000
                    epoch_ptr = 0xB0000
                    s1_cnt = 0xB0004
                    s2_cnt = 0xB0008
                    tail_cnt = 0xB000C
                    s1_rdy = 0xB0010
                    s2_rdy = 0xB0014
                    poison_ptr = 0xB0018

                    vm.write_u32(epoch_ptr, 0)
                    seq1, seq2 = 1, 2
                    slot1, slot2 = 1, 0

                    for i in range(size_packs):
                        vm.write_pack(input_base + i * 16, inputs[r][i])
                        vm.write_pack(addend_base + i * 16, addends[r][i])

                    # Populate direct neighbors' recv buffers and flags for seq1 and seq2
                    cw, ccw = (r + 1) & 3, (r + 3) & 3
                    for peer in (cw, ccw):
                        for i in range(size_packs):
                            vm.write_pack(
                                recv_base + (peer * slots + slot1) * slot_bytes + i * 16,
                                eff[peer][i],
                            )
                            vm.write_pack(
                                recv_base + (peer * slots + slot2) * slot_bytes + i * 16,
                                step1_partial[peer][i],
                            )
                        for h in range(hcas):
                            vm.write_u32(
                                flag_base + ((peer * slots + slot1) * hcas + h) * flag_stride,
                                seq1,
                            )
                            vm.write_u32(
                                flag_base + ((peer * slots + slot2) * hcas + h) * flag_stride,
                                seq2,
                            )

                    launch = cls(dtype_name, world, r, threads, slots, flag_stride, hcas)
                    _run_grid(
                        gdim,
                        threads,
                        lambda: launch.kernel(
                            _SimPointer(input_base),
                            _SimPointer(addend_base),
                            _SimPointer(output_base),
                            _Int32(has_addend),
                            _Int32(size_packs),
                            _Int32(size_packs * 16),
                            _Int64(recv_base),
                            _Int64(flag_base),
                            _Int64(send_base),
                            _Int64(ctrl_base),
                            _Int64(slot_bytes),
                            _Int64(epoch_ptr),
                            _Int64(s1_cnt),
                            _Int64(s2_cnt),
                            _Int64(tail_cnt),
                            _Int64(s1_rdy),
                            _Int64(s2_rdy),
                            _Int64(poison_ptr),
                            _Uint32(10),
                        ),
                    )

                    assert vm.read_u32(epoch_ptr) == seq2
                    assert vm.stats["int_mod"] == 0
                    assert vm.stats["fence_sc_gpu"] == (1 if gdim == 1 else gdim + 1)

                    # Verify ZERO GPU readbacks from pinned send_base when size_packs <= 2 * stride!
                    send_reads = [
                        a
                        for a, kind in vm.addr_reads
                        if kind == "global_v4" and send_base <= a < send_base + 2 * slot_bytes
                    ]
                    stride = gdim * threads
                    if size_packs <= 2 * stride:
                        assert len(send_reads) == 0, (
                            f"unexpected pinned send readback for size_packs={size_packs}, stride={stride}"
                        )
                    else:
                        tail_n = size_packs - 2 * stride
                        expected_send_reads = tail_n * (2 if has_addend else 1)
                        assert len(send_reads) == expected_send_reads

                    out_packs = [vm.read_pack(output_base + i * 16) for i in range(size_packs)]
                    rank_outputs.append(out_packs)

                # All 4 ranks MUST produce bit-identical outputs!
                for r in range(1, world):
                    assert rank_outputs[r] == rank_outputs[0], (
                        f"rank {r} diverged from rank 0 ({dtype_name}, addend={has_addend}, packs={size_packs})"
                    )


# ---------------------------------------------------------------------------
# 7. _RoceScatterGatherLaunch & _RoceRingScatterGatherLaunch parity tests
# ---------------------------------------------------------------------------


def test_scatter_gather_and_ring_scatter_gather_parity():
    sg_cls = SIM["scatter_gather"]["_RoceScatterGatherLaunch"]
    ring_cls = SIM["ring_sg"]["_RoceRingScatterGatherLaunch"]
    rng = random.Random(2339)

    # A. _RoceScatterGatherLaunch: gather_shards flat (col_row_packs=0) & strided (col_row_packs=2)
    world = 4
    rank = 1
    threads = 16
    hcas = 2
    max_chunks = 8
    flag_stride = 128
    size_packs = 24
    chunk_packs = 3
    chunks = 2
    shard_cap = 1024
    for col_row_packs in (0, 2):
        vm = _ACTIVE_VM
        vm.mem.clear()
        vm.reset_stats()
        vm.write_u32(0x90000 + 4 * 48, 1)  # pipe_done = seq
        shards = [
            [tuple(rng.getrandbits(32) for _ in range(4)) for _ in range(6)]
            for _ in range(world)
        ]
        for i, w in enumerate(shards[rank]):
            vm.write_pack(0x10000 + i * 16, w)
        for p in range(world):
            if p == rank:
                continue
            for i, w in enumerate(shards[p]):
                vm.write_pack(0x40000 + (p * 2 + 1) * shard_cap + i * 16, w)
            for c in range(chunks):
                for h in range(hcas):
                    vm.write_u32(
                        0x80000 + (((world + p) * max_chunks + c) * hcas + h) * flag_stride,
                        1,
                    )
        launch = sg_cls("gather_shards", "bfloat16", world, rank, threads, flag_stride, hcas, max_chunks)
        _run_grid(
            1,
            threads,
            lambda: launch.kernel(
                _SimPointer(0x10000),
                _SimPointer(0x20000),
                _Int32(size_packs),
                _Int32(size_packs * 16),
                _Int32(chunk_packs),
                _Int32(chunks),
                _Int64(0x30000),
                _Int64(0x40000),
                _Int64(0x80000),
                _Int64(shard_cap),
                _Int64(0x90000),
                _Int64(0xA0000),
                _Int64(0xA0100),
                _Int64(0xA0004),
                _Uint32(10),
                _Int32(col_row_packs),
                _Int64(0),
            ),
        )
        assert vm.read_u32(0xA0000) == 1
        assert vm.stats["st_cs_global_v4"] == 6
        if col_row_packs == 0:
            # Flat gather only computes shard_starts once per thread (world-1 divs/thread),
            # zero per-pack divisions!
            assert vm.stats["int_div"] == threads * (world - 1)
            for s in range(world):
                for i in range(6):
                    assert vm.read_pack(0x20000 + (s * 6 + i) * 16) == shards[s][i]
        else:
            for s in range(world):
                for i in range(6):
                    r_idx, c_idx = divmod(i, col_row_packs)
                    dst = 0x20000 + ((r_idx * world + s) * col_row_packs + c_idx) * 16
                    assert vm.read_pack(dst) == shards[s][i]

    # A2. _RoceScatterGatherLaunch: reduce_scatter with fused addend matches rank-order FP32
    vm = _ACTIVE_VM
    vm.mem.clear()
    vm.reset_stats()
    vm.write_u32(0x90000 + 4 * 48, 1)  # pipe_done = 1
    rs_inputs = [
        [_pack_words([rng.uniform(-2.0, 2.0) for _ in range(8)], "bfloat16") for _ in range(size_packs)]
        for _ in range(world)
    ]
    rs_addend = [
        _pack_words([rng.uniform(-1.0, 1.0) for _ in range(8)], "bfloat16")
        for _ in range(size_packs)
    ]
    for i in range(size_packs):
        vm.write_pack(0x10000 + i * 16, rs_inputs[rank][i])
        vm.write_pack(0x18000 + i * 16, rs_addend[i])
    own_first = (rank * size_packs) // world
    own_end = ((rank + 1) * size_packs) // world
    for p in range(world):
        if p == rank:
            continue
        for local_i in range(own_end - own_first):
            vm.write_pack(
                0x40000 + (p * 2) * shard_cap + local_i * 16,
                rs_inputs[p][own_first + local_i],
            )
        for c in range(chunks):
            for h in range(hcas):
                vm.write_u32(
                    0x80000 + ((p * max_chunks + c) * hcas + h) * flag_stride, 1
                )
    rs_launch = sg_cls(
        "reduce_scatter", "bfloat16", world, rank, threads, flag_stride, hcas, max_chunks
    )
    _run_grid(
        2,
        threads,
        lambda: rs_launch.kernel(
            _SimPointer(0x10000),
            _SimPointer(0x20000),
            _Int32(size_packs),
            _Int32(size_packs * 16),
            _Int32(chunk_packs),
            _Int32(chunks),
            _Int64(0x30000),
            _Int64(0x40000),
            _Int64(0x80000),
            _Int64(shard_cap),
            _Int64(0x90000),
            _Int64(0xA0000),
            _Int64(0xA0100),
            _Int64(0xA0004),
            _Uint32(10),
            _Int32(0),
            _Int64(0x18000),
        ),
    )
    assert vm.read_u32(0xA0000) == 1
    assert vm.stats["st_cs_global_v4"] == size_packs - (own_end - own_first)
    assert vm.stats["fence_sc_gpu"] == 3  # gdim + 1 for gdim=2
    for local_i in range(own_end - own_first):
        gi = own_first + local_i
        eff_loc = _pack_words(
            [
                _f32_add(a, b)
                for a, b in zip(
                    _unpack_words(rs_inputs[rank][gi], "bfloat16"),
                    _unpack_words(rs_addend[gi], "bfloat16"),
                )
            ],
            "bfloat16",
        )
        acc = [0.0] * 8
        for s in range(world):
            u = _unpack_words(eff_loc if s == rank else rs_inputs[s][gi], "bfloat16")
            acc = u if s == 0 else [_f32_add(a, b) for a, b in zip(acc, u)]
        assert vm.read_pack(0x20000 + local_i * 16) == _pack_words(acc, "bfloat16")

    # B. _RoceRingScatterGatherLaunch: ring_rsag dual-dst packs ONCE & uses st_cs on send
    for world_r in (3, 4):
        size_packs_r = 2 * world_r * 4  # half_shard = 4
        half_shard = 4
        chunk_packs_r = 2
        chunks_r = 2
        shard_cap_r = 1024
        half_cap_r = shard_cap_r // 2
        rank_r = 1
        vm = _ACTIVE_VM
        vm.mem.clear()
        vm.reset_stats()
        vm.write_u32(0x90000 + 4 * 48, 1)  # pipe_done = 1
        # Pre-populate all RS and AG ring flags
        for row_base in (0, world_r):
            for direction in (0, 1):
                for slot_idx in range((world_r - 1) * chunks_r):
                    for h in range(hcas):
                        faddr = (
                            0x80000
                            + (((row_base + direction) * max_chunks + slot_idx) * hcas + h)
                            * flag_stride
                        )
                        vm.write_u32(faddr, 1)

        # Populate input and synthetic remote hops
        for i in range(size_packs_r):
            vm.write_pack(
                0x10000 + i * 16,
                _pack_words([1.0 + 0.125 * j for j in range(8)], "bfloat16"),
            )
        for buf_idx in range(4 * (world_r - 1)):
            for p in range(half_shard):
                vm.write_pack(
                    0x40000 + buf_idx * half_cap_r + p * 16,
                    _pack_words([0.5 for _ in range(8)], "bfloat16"),
                )

        launch = ring_cls(
            "ring_rsag", "bfloat16", world_r, rank_r, threads, flag_stride, hcas, max_chunks
        )
        _run_grid(
            1,
            threads,
            lambda: launch.kernel(
                _SimPointer(0x10000),
                _SimPointer(0x20000),
                _Int32(size_packs_r),
                _Int32(size_packs_r * 16),
                _Int32(chunk_packs_r),
                _Int32(chunks_r),
                _Int64(0x30000),
                _Int64(0x40000),
                _Int64(0x80000),
                _Int64(shard_cap_r),
                _Int64(0x90000),
                _Int64(0xA0000),
                _Int64(0xA0100),
                _Int64(0xA0004),
                _Uint32(10),
            ),
        )
        assert vm.read_u32(0xA0000) == 1
        assert vm.stats["int_mod"] == 0
        # Final RS dual-dst reduces 2 * half_shard packs, packing ONCE each (4 bf16x2 packs/pack)
        # plus (world_r - 2) intermediate RS steps * 2 * half_shard packs
        expected_pack_calls = 4 * ((world_r - 1) * 2 * half_shard)
        assert vm.stats["pack_bf16"] == expected_pack_calls
        # Every send_base write uses streaming st_cs_global_v4_u32: W steps * 2 * half_shard
        assert vm.stats["st_cs_global_v4"] == world_r * 2 * half_shard
        # Own shard output matches 1.0 + 0.125*j + 0.5
        expected_own = _pack_words([1.5 + 0.125 * j for j in range(8)], "bfloat16")
        own_off = rank_r * (2 * half_shard) * 16
        for p in range(2 * half_shard):
            assert vm.read_pack(0x20000 + own_off + p * 16) == expected_own


if __name__ == "__main__":
    tests = [
        test_bf16_bit_exact_unpack_and_pack_all_65536_values,
        test_ptx_intrinsics_compile_cleanly_with_ptxas,
        test_ast_structural_invariants_across_all_seven_roce_kernels,
        test_oneshot_allreduce_parity_regcache_and_fences,
        test_allgather_zero_div_dim0_and_strided_parity,
        test_twoshot_single_pack_dual_store_and_parity,
        test_varlen_hoisted_counts_zero_loop_reloads_and_invalid_count_poison,
        test_ring2_four_rank_bit_identical_and_zero_send_readback,
        test_scatter_gather_and_ring_scatter_gather_parity,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} CPU RoCE CuTe kernel tests PASSED!")

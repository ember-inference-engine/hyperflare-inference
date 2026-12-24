# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU-only differential & memory-traffic tests for sampling, logprobs, engram, and ngram_delivery."""

from __future__ import annotations

import ast
import math
import re
import struct
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLING_PATH = REPO_ROOT / "ignition" / "components" / "sampling.py"
LOGPROBS_PATH = REPO_ROOT / "ignition" / "components" / "logprobs.py"
ENGRAM_PATH = REPO_ROOT / "ignition" / "components" / "engram.py"
NGRAM_PATH = REPO_ROOT / "ignition" / "components" / "ngram_delivery.py"
REF_SCORE_PATH = REPO_ROOT / "tests" / "components" / "sampling_score_reference.py"


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _bits_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def _f32_to_bf16_bits(x: float) -> int:
    u = _f32_bits(x)
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return ((u >> 16) | 0x0040) & 0xFFFF
    rounding = 0x7FFF + ((u >> 16) & 1)
    return ((u + rounding) >> 16) & 0xFFFF


def _bf16_bits_to_f32(b: int) -> float:
    return _bits_to_f32((b & 0xFFFF) << 16)


class _DType:
    def __init__(self, name: str) -> None:
        self.name = name


class _MemBuf:
    """Flat typed buffer with per-element read/write/atomic counters."""

    def __init__(self, data: list, dtype: _DType, name: str = "") -> None:
        self.data = [_f32(x) for x in data] if dtype is _TL_F32 else list(data)
        self.dtype = dtype
        self.name = name
        self.loads = 0
        self.stores = 0
        self.atomics = 0

    def reset_counts(self) -> None:
        self.loads = 0
        self.stores = 0
        self.atomics = 0


class _Ptr:
    def __init__(self, buf: _MemBuf, offset) -> None:
        self.buf = buf
        self.offset = offset

    def __add__(self, delta):
        return _Ptr(self.buf, _binop(self.offset, delta, lambda a, b: a + b))

    def __radd__(self, delta):
        return self.__add__(delta)


def _is_vec(x) -> bool:
    return isinstance(x, _Val) and x.shape != ()


def _val_list(x, n: int) -> list:
    if isinstance(x, _Val):
        if x.shape == ():
            return [x.data] * n
        assert len(x.data) == n
        return list(x.data)
    return [x] * n


def _val_scalar(x):
    if isinstance(x, _Val):
        assert x.shape == ()
        return x.data
    return x


def _coerce_f32(v):
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    if isinstance(v, int):
        return _f32(float(v))
    return _f32(v)


def _binop(a, b, fn, dtype: _DType | None = None):
    if _is_vec(a) or _is_vec(b):
        n = len(a.data) if _is_vec(a) else len(b.data)
        la = _val_list(a, n)
        lb = _val_list(b, n)
        out = [fn(x, y) for x, y in zip(la, lb, strict=True)]
        d = dtype or (a.dtype if isinstance(a, _Val) else b.dtype)
        return _Val(out, (n,), d)
    sa = _val_scalar(a)
    sb = _val_scalar(b)
    d = dtype or (a.dtype if isinstance(a, _Val) else getattr(b, "dtype", _TL_I32))
    return _Val(fn(sa, sb), (), d)


def _fdiv(a, b):
    fa, fb = float(a), float(b)
    if math.isnan(fa) or math.isnan(fb):
        return _bits_to_f32(0x7FC00000)
    if fb == 0.0:
        if fa == 0.0:
            return _bits_to_f32(0x7FC00000)
        sign = math.copysign(1.0, fa) * math.copysign(1.0, fb)
        return math.copysign(float("inf"), sign)
    try:
        return _f32(fa / fb)
    except OverflowError:
        sign = math.copysign(1.0, fa) * math.copysign(1.0, fb)
        return math.copysign(float("inf"), sign)


def _fmul(a, b):
    fa, fb = float(a), float(b)
    if math.isnan(fa) or math.isnan(fb):
        return _bits_to_f32(0x7FC00000)
    try:
        return _f32(fa * fb)
    except OverflowError:
        sign = math.copysign(1.0, fa) * math.copysign(1.0, fb)
        return math.copysign(float("inf"), sign)


def _fsub(a, b):
    fa, fb = float(a), float(b)
    if math.isnan(fa) or math.isnan(fb):
        return _bits_to_f32(0x7FC00000)
    try:
        return _f32(fa - fb)
    except OverflowError:
        return math.copysign(float("inf"), fa)


def _is_float_pair(a, b) -> bool:
    for v in (a, b):
        if isinstance(v, _Val) and v.dtype in (_TL_F32, _TL_BF16):
            return True
        if isinstance(v, float):
            return True
    return False


class _Val:
    def __init__(self, data, shape: tuple[int, ...], dtype: _DType) -> None:
        self.data = data
        self.shape = shape
        self.dtype = dtype

    def __bool__(self) -> bool:
        assert self.shape == ()
        return bool(self.data)

    def _map(self, fn, dtype: _DType | None = None):
        d = dtype or self.dtype
        if self.shape == ():
            return _Val(fn(self.data), (), d)
        return _Val([fn(x) for x in self.data], self.shape, d)

    def to(self, dtype: _DType, bitcast: bool = False):
        if bitcast:
            if self.dtype is _TL_F32 and dtype is _TL_I32:
                return self._map(
                    lambda x: struct.unpack("<i", struct.pack("<f", x))[0], _TL_I32
                )
            if self.dtype is _TL_F32 and dtype is _TL_U32:
                return self._map(_f32_bits, _TL_U32)
            if self.dtype in (_TL_U32, _TL_I32) and dtype is _TL_F32:
                return self._map(_bits_to_f32, _TL_F32)
            raise NotImplementedError((self.dtype.name, dtype.name))
        if dtype is _TL_F32:
            if self.dtype is _TL_BF16:
                return self._map(_bf16_bits_to_f32, _TL_F32)
            return self._map(_coerce_f32, _TL_F32)
        if dtype is _TL_BF16:
            return self._map(_f32_to_bf16_bits, _TL_BF16)
        if dtype is _TL_I32:
            return self._map(lambda x: int(x), _TL_I32)
        if dtype is _TL_I64:
            return self._map(lambda x: int(x), _TL_I64)
        if dtype is _TL_U32:
            return self._map(lambda x: int(x) & 0xFFFFFFFF, _TL_U32)
        if dtype is _TL_U64:
            return self._map(lambda x: int(x) & 0xFFFFFFFFFFFFFFFF, _TL_U64)
        if dtype is _TL_I1:
            return self._map(bool, _TL_I1)
        raise NotImplementedError(dtype.name)

    def __add__(self, o):
        if isinstance(o, _Ptr):
            return o.__add__(self)
        if _is_float_pair(self, o):
            return _binop(self, o, lambda a, b: _f32(float(a) + float(b)), _TL_F32)
        return _binop(self, o, lambda a, b: a + b)

    def __radd__(self, o):
        return self.__add__(o)

    def __sub__(self, o):
        if _is_float_pair(self, o):
            return _binop(self, o, _fsub, _TL_F32)
        return _binop(self, o, lambda a, b: a - b)

    def __rsub__(self, o):
        if _is_float_pair(self, o):
            return _binop(o, self, _fsub, _TL_F32)
        return _binop(o, self, lambda a, b: a - b)

    def __mul__(self, o):
        if _is_float_pair(self, o):
            return _binop(self, o, _fmul, _TL_F32)
        return _binop(self, o, lambda a, b: a * b)

    def __rmul__(self, o):
        return self.__mul__(o)

    def __truediv__(self, o):
        return _binop(self, o, _fdiv, _TL_F32)

    def __floordiv__(self, o):
        return _binop(self, o, lambda a, b: a // b)

    def __mod__(self, o):
        return _binop(self, o, lambda a, b: a % b)

    def __lshift__(self, o):
        return _binop(self, o, lambda a, b: a << b)

    def __rshift__(self, o):
        return _binop(self, o, lambda a, b: a >> b)

    def __and__(self, o):
        if self.dtype is _TL_I1:
            return _binop(self, o, lambda a, b: bool(a) and bool(b), _TL_I1)
        return _binop(self, o, lambda a, b: a & b)

    def __rand__(self, o):
        return self.__and__(o)

    def __or__(self, o):
        if self.dtype is _TL_I1:
            return _binop(self, o, lambda a, b: bool(a) or bool(b), _TL_I1)
        return _binop(self, o, lambda a, b: a | b)

    def __ror__(self, o):
        return self.__or__(o)

    def __xor__(self, o):
        return _binop(self, o, lambda a, b: a ^ b)

    def __invert__(self):
        if self.dtype is _TL_I1:
            return self._map(lambda x: not bool(x), _TL_I1)
        if self.dtype is _TL_U32:
            return self._map(lambda x: (~x) & 0xFFFFFFFF, _TL_U32)
        return self._map(lambda x: ~x)

    def __lt__(self, o):
        return _binop(self, o, lambda a, b: a < b, _TL_I1)

    def __le__(self, o):
        return _binop(self, o, lambda a, b: a <= b, _TL_I1)

    def __gt__(self, o):
        return _binop(self, o, lambda a, b: a > b, _TL_I1)

    def __ge__(self, o):
        return _binop(self, o, lambda a, b: a >= b, _TL_I1)

    def __eq__(self, o):
        return _binop(self, o, lambda a, b: a == b, _TL_I1)

    def __ne__(self, o):
        return _binop(self, o, lambda a, b: a != b, _TL_I1)


_TL_F32 = _DType("float32")
_TL_BF16 = _DType("bfloat16")
_TL_I32 = _DType("int32")
_TL_I64 = _DType("int64")
_TL_U32 = _DType("uint32")
_TL_U64 = _DType("uint64")
_TL_I1 = _DType("int1")


class _MiniTL:
    constexpr = object
    float32 = _TL_F32
    bfloat16 = _TL_BF16
    int32 = _TL_I32
    int64 = _TL_I64
    uint32 = _TL_U32
    uint64 = _TL_U64
    int1 = _TL_I1

    def __init__(self) -> None:
        self.pid = (0, 0, 0)
        self.sort_calls = 0

    def program_id(self, axis: int):
        return _Val(self.pid[axis], (), _TL_I32)

    def arange(self, start: int, stop: int):
        return _Val(list(range(start, stop)), (stop - start,), _TL_I32)

    def full(self, shape, value, dtype):
        if shape == ():
            return _Val(value, (), dtype)
        assert len(shape) == 1
        return _Val([value] * shape[0], shape, dtype)

    def zeros(self, shape, dtype):
        v = 0.0 if dtype is _TL_F32 else 0
        return self.full(shape, v, dtype)

    def load(self, ptr: _Ptr, mask=None, other=0):
        buf = ptr.buf
        off = ptr.offset
        if _is_vec(off) or _is_vec(mask):
            n = len(off.data) if _is_vec(off) else len(mask.data)
            offs = _val_list(off, n)
            masks = _val_list(mask, n) if mask is not None else [True] * n
            out = []
            for o, m in zip(offs, masks, strict=True):
                if m:
                    buf.loads += 1
                    out.append(buf.data[int(o)])
                else:
                    out.append(other)
            return _Val(out, (n,), buf.dtype)
        m = bool(_val_scalar(mask)) if mask is not None else True
        if m:
            buf.loads += 1
            return _Val(buf.data[int(_val_scalar(off))], (), buf.dtype)
        return _Val(other, (), buf.dtype)

    def store(self, ptr: _Ptr, value, mask=None):
        buf = ptr.buf
        off = ptr.offset
        if _is_vec(off) or _is_vec(value) or _is_vec(mask):
            n = (
                len(off.data)
                if _is_vec(off)
                else len(value.data)
                if _is_vec(value)
                else len(mask.data)
            )
            offs = _val_list(off, n)
            vals = _val_list(value, n)
            masks = _val_list(mask, n) if mask is not None else [True] * n
            for o, v, m in zip(offs, vals, masks, strict=True):
                if m:
                    buf.stores += 1
                    buf.data[int(o)] = v
            return
        m = bool(_val_scalar(mask)) if mask is not None else True
        if m:
            buf.stores += 1
            buf.data[int(_val_scalar(off))] = _val_scalar(value)

    def atomic_or(self, ptr: _Ptr, value, sem=None):
        del sem
        ptr.buf.atomics += 1
        idx = int(_val_scalar(ptr.offset))
        ptr.buf.data[idx] |= int(_val_scalar(value))

    def where(self, cond, x, y):
        if _is_vec(cond) or _is_vec(x) or _is_vec(y):
            n = (
                len(cond.data)
                if _is_vec(cond)
                else len(x.data)
                if _is_vec(x)
                else len(y.data)
            )
            lc = _val_list(cond, n)
            lx = _val_list(x, n)
            ly = _val_list(y, n)
            d = (
                x.dtype
                if isinstance(x, _Val)
                else y.dtype
                if isinstance(y, _Val)
                else (_TL_F32 if isinstance(x, float) or isinstance(y, float) else _TL_I32)
            )
            return _Val([a if c else b for c, a, b in zip(lc, lx, ly, strict=True)], (n,), d)
        d = x.dtype if isinstance(x, _Val) else getattr(y, "dtype", _TL_I32)
        return _Val(_val_scalar(x) if _val_scalar(cond) else _val_scalar(y), (), d)

    def sum(self, x: _Val, axis: int):
        del axis
        return _Val(sum(x.data), (), x.dtype)

    def max(self, x: _Val, axis: int):
        del axis
        return _Val(max(x.data), (), x.dtype)

    def maximum(self, a, b):
        return _binop(a, b, max)

    def abs(self, x: _Val):
        return x._map(abs)

    def exp(self, x: _Val):
        return x._map(lambda v: _f32(math.exp(v)), _TL_F32)

    def log(self, x: _Val):
        return x._map(lambda v: _f32(math.log(v)), _TL_F32)

    def sort(self, x: _Val, descending: bool = False):
        self.sort_calls += 1
        return _Val(sorted(x.data, reverse=descending), x.shape, x.dtype)


class _MiniTriton:
    @staticmethod
    def jit(fn=None, **_kw):
        return (lambda f: f) if fn is None else fn

    @staticmethod
    def next_power_of_2(n: int) -> int:
        p = 1
        while p < n:
            p <<= 1
        return p


def _load_kernels(path: Path, names: tuple[str, ...], tl: _MiniTL, extra: dict | None = None):
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    wanted = set(names)
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            selected.append(node)
    mod = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns = {"tl": tl, "triton": _MiniTriton()}
    if extra:
        ns.update(extra)
    exec(compile(mod, str(path), "exec"), ns)
    return ns


def test_scores_bit_exact_and_hbm_elision():
    tl_ref = _MiniTL()
    tl_opt = _MiniTL()
    ref_fn = _load_kernels(REF_SCORE_PATH, ("scores_reference",), tl_ref)["scores_reference"]
    opt_fn = _load_kernels(SAMPLING_PATH, ("_scores",), tl_opt)["_scores"]

    V, BLOCK, SLOTS = 32, 16, 4
    WORDS = (V + 31) // 32
    special_bits = [
        0,
        0x80000000,
        1,
        0x80000001,
        0x007FFFFF,
        0x807FFFFF,
        0x00800000,
        0x80800000,
        0x3F800000,
        0xBF800000,
        0x7F800000,
        0xFF800000,
        0x7FC00001,
        0x7F800001,
    ]
    base_logits = [_bits_to_f32(b) for b in special_bits] + [
        _f32((i - 9) * 0.375) for i in range(V - len(special_bits))
    ]

    # Row 0: neutral + grammar OFF
    # Row 1: neutral + grammar ON (must NOT touch Counts!)
    # Row 2: non-neutral penalties + grammar OFF (must NOT touch Grammar!)
    # Row 3: negative-zero presence/frequency + grammar ON
    # Row 4: inactive row >= Live (must NOT touch Logits/Params/Counts/Grammar!)
    # Row 5: invalid slot=-1 (must NOT touch Logits/Params/Counts/Grammar!)
    rows = 6
    logits_data = base_logits * rows
    slots_data = [0, 1, 2, 3, 0, -1]
    epochs_data = [7, 7, 7, 7, 7, 7]
    live_data = [4]
    gen_data = [7, 7, 7, 7]
    status_data = [1, 1, 1, 1]
    counts_data = [(i % 3) for i in range(SLOTS * V)]
    params_data = [
        1.0, 1.0, 0.0, 1.0, 0.0, 0.0,       # slot 0: neutral
        0.7, 1.0, 0.0, 1.0, 0.0, 0.0,       # slot 1: neutral + temp 0.7
        0.8, 1.0, 0.0, 1.25, 0.2, 0.05,     # slot 2: penalties
        1.0, 1.0, 0.0, 1.0, -0.0, -0.0,     # slot 3: negative zero
    ]
    grammar_data = [0xAAAAAAAA, 0x55555555, 0xFFFFFFFF, 0x0F0F0F0F]
    grammar_enabled_data = [0, 1, 0, 1]

    def _run_all(fn, tl_obj):
        out = _MemBuf([float("nan")] * (rows * V), _TL_F32, "scores")
        logits = _MemBuf(logits_data, _TL_F32, "logits")
        counts = _MemBuf(counts_data, _TL_I32, "counts")
        grammar = _MemBuf(grammar_data, _TL_I32, "grammar")
        per_row_stats = []
        for r in range(rows):
            logits.reset_counts()
            counts.reset_counts()
            grammar.reset_counts()
            for b in range(V // BLOCK):
                tl_obj.pid = (r, b, 0)
                fn(
                    _Ptr(logits, 0),
                    _Ptr(out, 0),
                    _Ptr(_MemBuf(slots_data, _TL_I32), 0),
                    _Ptr(_MemBuf(epochs_data, _TL_I64), 0),
                    _Ptr(_MemBuf(live_data, _TL_I32), 0),
                    _Ptr(_MemBuf(gen_data, _TL_I64), 0),
                    _Ptr(_MemBuf(status_data, _TL_I32), 0),
                    _Ptr(counts, 0),
                    _Ptr(_MemBuf(params_data, _TL_F32), 0),
                    _Ptr(grammar, 0),
                    _Ptr(_MemBuf(grammar_enabled_data, _TL_I32), 0),
                    V,
                    WORDS,
                    BLOCK,
                    SLOTS,
                )
            per_row_stats.append((logits.loads, counts.loads, grammar.loads))
        return out.data, per_row_stats

    ref_out, _ = _run_all(ref_fn, tl_ref)
    opt_out, stats = _run_all(opt_fn, tl_opt)

    assert [_f32_bits(x) for x in opt_out] == [_f32_bits(x) for x in ref_out]
    # Row 0 (neutral, grammar OFF): 0 counts, 0 grammar
    assert stats[0] == (V, 0, 0)
    # Row 1 (neutral, grammar ON): 0 counts!
    assert stats[1] == (V, 0, V)
    # Row 2 (penalties, grammar OFF): 0 grammar!
    assert stats[2] == (V, V, 0)
    # Row 3 (negative zero, grammar ON): both loaded
    assert stats[3] == (V, V, V)
    # Row 4 & 5 (inactive / invalid): 0 logits, 0 counts, 0 grammar!
    assert stats[4] == (0, 0, 0)
    assert stats[5] == (0, 0, 0)


def test_sanitize_minp_normalize_zero_noop_hbm():
    tl = _MiniTL()
    ns = _load_kernels(
        SAMPLING_PATH,
        ("_sanitize_scores", "_mask_min_p", "_normalize_probs"),
        tl,
    )
    V, BLOCK = 32, 16

    # 1) _sanitize_scores: finite row -> 0 reads, 0 writes; NaN/inf/-inf -> 0 reads, V writes.
    scores = _MemBuf([float(i) for i in range(4 * V)], _TL_F32)
    maxima = _MemBuf([3.5, float("nan"), float("inf"), float("-inf")], _TL_F32)
    for r, expected_rw in ((0, (0, 0)), (1, (0, V)), (2, (0, V)), (3, (0, V))):
        scores.reset_counts()
        for b in range(V // BLOCK):
            tl.pid = (r, b, 0)
            ns["_sanitize_scores"](_Ptr(scores, 0), _Ptr(maxima, 0), V, BLOCK)
        assert (scores.loads, scores.stores) == expected_rw
    assert scores.data[:V] == [float(i) for i in range(V)]
    for r in (1, 2, 3):
        assert scores.data[r * V] == 0.0
        assert all(x == float("-inf") for x in scores.data[r * V + 1 : (r + 1) * V])

    # 2) _mask_min_p: INPLACE=True with min_p=0 & finite non-neg max -> 0 reads, 0 writes!
    probs = _MemBuf([0.5, 0.25, 0.15, 0.10] + [0.0] * (V - 4) + [0.4, 0.3, 0.2, 0.1] + [0.0] * (V - 4), _TL_F32)
    pmax = _MemBuf([0.5, 0.4], _TL_F32)
    min_p = _MemBuf([0.0, 0.5], _TL_F32)
    probs.reset_counts()
    for b in range(V // BLOCK):
        tl.pid = (0, b, 0)
        ns["_mask_min_p"](_Ptr(probs, 0), _Ptr(probs, 0), _Ptr(pmax, 0), _Ptr(min_p, 0), V, BLOCK, True)
    assert (probs.loads, probs.stores) == (0, 0)
    probs.reset_counts()
    for b in range(V // BLOCK):
        tl.pid = (1, b, 0)
        ns["_mask_min_p"](_Ptr(probs, 0), _Ptr(probs, 0), _Ptr(pmax, 0), _Ptr(min_p, 0), V, BLOCK, True)
    assert (probs.loads, probs.stores) == (V, V)
    assert probs.data[V : V + 4] == [_f32(0.4), _f32(0.3), _f32(0.2), _f32(0.0)]  # threshold = 0.5 * 0.4 = 0.2

    # 3) _normalize_probs: mass=1.0 -> 0 R/W; mass=0/NaN -> 0 reads, V writes; mass=0.5 -> scaled.
    pbuf = _MemBuf(
        [0.6, 0.4] + [0.0] * (V - 2)
        + [0.25, 0.25] + [0.0] * (V - 2)
        + [0.1, 0.2] + [0.0] * (V - 2),
        _TL_F32,
    )
    mass = _MemBuf([1.0, 0.5, 0.0], _TL_F32)
    for r, expected_rw in ((0, (0, 0)), (1, (V, V)), (2, (0, V))):
        pbuf.reset_counts()
        for b in range(V // BLOCK):
            tl.pid = (r, b, 0)
            ns["_normalize_probs"](_Ptr(pbuf, 0), _Ptr(mass, 0), V, BLOCK)
        assert (pbuf.loads, pbuf.stores) == expected_rw
    assert pbuf.data[V : V + 2] == [0.5, 0.5]
    assert pbuf.data[2 * V] == 1.0 and all(x == 0.0 for x in pbuf.data[2 * V + 1 : 3 * V])


def test_admission_validate_and_copy_elision():
    tl = _MiniTL()
    ns = _load_kernels(SAMPLING_PATH, ("_admission_validate", "_admission_copy"), tl)
    V, BLOCK, SLOTS, CAP = 64, 16, 4, 4
    WORDS = (V + 31) // 32  # = 2 (< BLOCK=16, so blocks 1..3 skip grammar!)

    count = _MemBuf([2], _TL_I32)
    slots = _MemBuf([0, 1, 0, 0], _TL_I32)
    epochs = _MemBuf([2, 2, 0, 0], _TL_I64)
    params = _MemBuf([1.0, 1.0, 0.0, 1.0, 0.0, 0.0] * 4, _TL_F32)
    top_k = _MemBuf([0, 0, 0, 0], _TL_I32)
    budget = _MemBuf([10, 10, 0, 0], _TL_I64)
    eos = _MemBuf([0] * 32, _TL_I64)
    eos_cnt = _MemBuf([0, 0, 0, 0], _TL_I32)
    hist = _MemBuf([0] * (CAP * V), _TL_I32)
    # Plant a negative histogram entry in row 1, block 3 (> 0) to verify non-zero block catches it!
    hist.data[1 * V + 55] = -1
    gram_en = _MemBuf([0, 0, 0, 0], _TL_I32)
    gen = _MemBuf([1, 1, 0, 0], _TL_I64)
    errors = _MemBuf([0, 0, 0, 0], _TL_I32)

    for r in range(CAP):
        for b in range(V // BLOCK):
            tl.pid = (r, b, 0)
            ns["_admission_validate"](
                _Ptr(count, 0),
                _Ptr(slots, 0),
                _Ptr(epochs, 0),
                _Ptr(params, 0),
                _Ptr(top_k, 0),
                _Ptr(budget, 0),
                _Ptr(eos, 0),
                _Ptr(eos_cnt, 0),
                _Ptr(hist, 0),
                _Ptr(gram_en, 0),
                _Ptr(gen, 0),
                _Ptr(errors, 0),
                V,
                CAP,
                BLOCK,
                SLOTS,
            )
    assert errors.data == [0, 1, 0, 0]
    # Only the single invalid block (row 1, block 3) issued an atomic_or!
    assert errors.atomics == 1

    # _admission_copy: grammar copy runs ONLY for block 0 (block_start < WORDS).
    in_gram = _MemBuf([0x12345678] * (CAP * WORDS), _TL_I32)
    out_gram = _MemBuf([0] * (SLOTS * WORDS), _TL_I32)
    out_hist = _MemBuf([0] * (SLOTS * V), _TL_I32)
    for b in range(V // BLOCK):
        tl.pid = (0, b, 0)
        ns["_admission_copy"](
            _Ptr(count, 0),
            _Ptr(slots, 0),
            _Ptr(errors, 0),
            _Ptr(hist, 0),
            _Ptr(in_gram, 0),
            _Ptr(out_hist, 0),
            _Ptr(out_gram, 0),
            V,
            WORDS,
            BLOCK,
        )
    assert in_gram.loads == WORDS and out_gram.stores == WORDS


def test_logprobs_short_circuit_and_candidates_skip_when_counts_positive():
    tl = _MiniTL()
    ns = _load_kernels(
        LOGPROBS_PATH,
        ("_sort_key", "_position", "_statistics", "_candidates"),
        tl,
        extra={"EMITTED_COUNT_FIELD": 8, "VECTOR_TOKENS_FIELD": 16, "TOKEN_FIELD": 4},
    )
    SLOTS, FIELDS, V, BLOCK, TILES, CANDS = 4, 24, 32, 16, 2, 4
    records = _MemBuf([0] * (SLOTS * FIELDS), _TL_I64)
    # Slot 0: epoch 5, count 1, token 3
    records.data[0 * FIELDS + 0] = 5
    records.data[0 * FIELDS + 8] = 1
    records.data[0 * FIELDS + 16] = 3
    # Slot 1: epoch 6, count 1, token 7 (specific token_ids count=2 -> _candidates MUST skip!)
    records.data[1 * FIELDS + 0] = 6
    records.data[1 * FIELDS + 8] = 1
    records.data[1 * FIELDS + 16] = 7

    frame = _MemBuf([0], _TL_I32)
    requested = _MemBuf([0, 1, 0, 0], _TL_I32)  # slot 0 unrequested, slot 1 requested
    slots = _MemBuf([0, 1, 2, 3], _TL_I32)
    epochs = _MemBuf([5, 6, 7, 8], _TL_I64)
    live = _MemBuf([2], _TL_I32)
    logits = _MemBuf([float(i) for i in range(4 * V)], _TL_F32)
    lse = _MemBuf([1.0] * 4, _TL_F32)
    keys = _MemBuf([0] * (4 * TILES * CANDS), _TL_U64)
    counts = _MemBuf([0, 2, 0, 0], _TL_I32)

    # Row 2 >= Live: 0 loads on Slots, Requested, Frame, Records!
    for buf in (slots, requested, frame, records):
        buf.reset_counts()
    tl.pid = (2, 0, 0)
    ns["_statistics"](
        _Ptr(logits, 0), _Ptr(records, 0), _Ptr(frame, 0), _Ptr(requested, 0),
        _Ptr(slots, 0), _Ptr(epochs, 0), _Ptr(live, 0),
        _Ptr(_MemBuf([0.0] * 16, _TL_F32), 0), V, 1, TILES, SLOTS, FIELDS, BLOCK,
    )
    assert (slots.loads, requested.loads, frame.loads, records.loads) == (0, 0, 0, 0)

    # Row 0 (slot 0, Requested==0): touches Slots & Requested, NEVER Frame or Records!
    for buf in (slots, requested, frame, records):
        buf.reset_counts()
    tl.pid = (0, 0, 0)
    ns["_statistics"](
        _Ptr(logits, 0), _Ptr(records, 0), _Ptr(frame, 0), _Ptr(requested, 0),
        _Ptr(slots, 0), _Ptr(epochs, 0), _Ptr(live, 0),
        _Ptr(_MemBuf([0.0] * 16, _TL_F32), 0), V, 1, TILES, SLOTS, FIELDS, BLOCK,
    )
    assert (slots.loads, requested.loads, frame.loads, records.loads) == (1, 1, 0, 0)

    # Row 1 (slot 1, Requested==1, Counts[1]==2 > 0): _candidates MUST skip logits/sort/keys!
    logits.reset_counts()
    keys.reset_counts()
    tl.sort_calls = 0
    tl.pid = (1, 0, 0)
    ns["_candidates"](
        _Ptr(logits, 0), _Ptr(records, 0), _Ptr(frame, 0), _Ptr(requested, 0),
        _Ptr(slots, 0), _Ptr(epochs, 0), _Ptr(live, 0), _Ptr(lse, 0), _Ptr(keys, 0),
        V, 1, TILES, SLOTS, FIELDS, BLOCK, CANDS, _Ptr(counts, 0), True,
    )
    assert logits.loads == 0 and keys.stores == 0 and tl.sort_calls == 0

    # When Counts[1]==0 (top-K mode): _candidates runs and populates keys!
    counts.data[1] = 0
    ns["_candidates"](
        _Ptr(logits, 0), _Ptr(records, 0), _Ptr(frame, 0), _Ptr(requested, 0),
        _Ptr(slots, 0), _Ptr(epochs, 0), _Ptr(live, 0), _Ptr(lse, 0), _Ptr(keys, 0),
        V, 1, TILES, SLOTS, FIELDS, BLOCK, CANDS, _Ptr(counts, 0), True,
    )
    assert logits.loads == BLOCK and keys.stores == CANDS and tl.sort_calls == 1


def test_engram_compact_lookup_and_ngram_copy_early_exits():
    tl = _MiniTL()
    engram_ns = _load_kernels(ENGRAM_PATH, ("_compact_lookup",), tl)
    ngram_ns = _load_kernels(NGRAM_PATH, ("_copy_requests",), tl)

    T, HEADS, ROWS = 3, 2, 10
    weight = _MemBuf([1.5] * (T * HEADS * 256), _TL_F32)
    scales = _MemBuf([127, 0, 255, 128, 127, 127, 127, 127] * (T * HEADS), _TL_U32)
    # Token 0 head 0: local (row=3); Token 0 head 1: non-local (row=-1); Token 1..2: inactive (nt=1)
    hashes = _MemBuf([3, -1, 4, 5, 6, 7], _TL_I32)
    num_tokens = _MemBuf([1], _TL_I32)
    out = _MemBuf([0xDEAD] * (T * HEADS * 256), _TL_BF16)

    # Active local CTA (0, 0)
    weight.reset_counts()
    scales.reset_counts()
    hashes.reset_counts()
    tl.pid = (0, 0, 0)
    engram_ns["_compact_lookup"](
        _Ptr(weight, 0), _Ptr(scales, 0), _Ptr(hashes, 0), _Ptr(num_tokens, 0), _Ptr(out, 0),
        T, T, HEADS, ROWS,
    )
    assert hashes.loads == 1 and weight.loads == 256 and scales.loads == 256
    # Group 0 (exp=127 -> 1.0): 1.5; Group 1 (exp=0 -> 2^-127): 1.5*2^-127 (underflows to 0.0 in bf16); Group 2 (exp=255 -> NaN)
    assert _bf16_bits_to_f32(out.data[0]) == 1.5
    assert math.isnan(_bf16_bits_to_f32(out.data[64]))
    assert _bf16_bits_to_f32(out.data[96]) == 3.0

    # Active non-local CTA (0, 1): loads hash, 0 weight/scale loads, zeros out!
    weight.reset_counts()
    scales.reset_counts()
    hashes.reset_counts()
    tl.pid = (0, 1, 0)
    engram_ns["_compact_lookup"](
        _Ptr(weight, 0), _Ptr(scales, 0), _Ptr(hashes, 0), _Ptr(num_tokens, 0), _Ptr(out, 0),
        T, T, HEADS, ROWS,
    )
    assert hashes.loads == 1 and weight.loads == 0 and scales.loads == 0
    assert all(b == 0 for b in out.data[256:512])

    # Inactive CTA (2, 0): 0 hash/weight/scale loads, zeros out!
    weight.reset_counts()
    scales.reset_counts()
    hashes.reset_counts()
    tl.pid = (2, 0, 0)
    engram_ns["_compact_lookup"](
        _Ptr(weight, 0), _Ptr(scales, 0), _Ptr(hashes, 0), _Ptr(num_tokens, 0), _Ptr(out, 0),
        T, T, HEADS, ROWS,
    )
    assert hashes.loads == 0 and weight.loads == 0 and scales.loads == 0
    assert all(b == 0 for b in out.data[4 * 256 : 5 * 256])

    # ngram_delivery._copy_requests: trailing block >= limit performs 0 ids loads & 0 mailbox stores!
    ids = _MemBuf(list(range(64)), _TL_I64)
    mailbox = _MemBuf([-7] * 64, _TL_I64)
    live_rows = _MemBuf([10], _TL_I32)
    ids.reset_counts()
    mailbox.reset_counts()
    tl.pid = (1, 0, 0)  # block_start = 16 >= limit=10
    ngram_ns["_copy_requests"](_Ptr(ids, 0), _Ptr(live_rows, 0), _Ptr(mailbox, 0), 64, 16, True)
    assert ids.loads == 0 and mailbox.stores == 0
    tl.pid = (0, 0, 0)
    ngram_ns["_copy_requests"](_Ptr(ids, 0), _Ptr(live_rows, 0), _Ptr(mailbox, 0), 64, 16, True)
    assert ids.loads == 10 and mailbox.stores == 10 and mailbox.data[:10] == list(range(10))


def test_complete_live_zero_skips_slot_epoch_scans():
    tl = _MiniTL()
    ns = _load_kernels(SAMPLING_PATH, ("_write_completion", "_complete"), tl)
    SLOTS, ROWS, V, CS, FIELDS = 4, 4, 32, 1, 20

    slots = _MemBuf([2, 0, 1, 2], _TL_I32)
    epochs = _MemBuf([5, 5, 5, 5], _TL_I64)
    live = _MemBuf([0], _TL_I32)
    gen = _MemBuf([5, 5, 5, 5], _TL_I64)
    consumed = _MemBuf([10, 20, 30, 40], _TL_I64)
    generated = _MemBuf([1, 2, 3, 4], _TL_I64)
    pending = _MemBuf([-1] * SLOTS, _TL_I64)
    status = _MemBuf([1] * SLOTS, _TL_I32)
    error = _MemBuf([0] * SLOTS, _TL_I32)
    counter = _MemBuf([0] * SLOTS, _TL_I64)
    counts = _MemBuf([0] * (SLOTS * V), _TL_I32)
    budget = _MemBuf([100] * SLOTS, _TL_I64)
    eos = _MemBuf([0] * (SLOTS * 8), _TL_I64)
    eos_cnt = _MemBuf([0] * SLOTS, _TL_I32)
    records = _MemBuf([-99] * (SLOTS * FIELDS), _TL_I64)
    frame = _MemBuf([0], _TL_I32)
    seq = _MemBuf([77], _TL_I64)

    # Live == 0: 0 loads from Slots or Epochs!
    slots.reset_counts()
    epochs.reset_counts()
    for s in range(SLOTS):
        tl.pid = (s, 0, 0)
        ns["_complete"](
            None, None, None, None,
            _Ptr(slots, 0), _Ptr(epochs, 0), _Ptr(live, 0), None,
            _Ptr(gen, 0), _Ptr(consumed, 0), _Ptr(generated, 0), _Ptr(pending, 0),
            _Ptr(status, 0), _Ptr(error, 0), _Ptr(counter, 0), _Ptr(counts, 0),
            _Ptr(budget, 0), _Ptr(eos, 0), _Ptr(eos_cnt, 0),
            _Ptr(records, 0), _Ptr(frame, 0), _Ptr(seq, 0),
            V, ROWS, CS, FIELDS, False, SLOTS,
        )
    assert slots.loads == 0 and epochs.loads == 0
    assert all(records.data[s * FIELDS + 0] == 0 for s in range(SLOTS))

    # Live == 4 with duplicate slot 2 at rows 0 and 3: sets status=3, error=4 on slot 2!
    live.data[0] = 4
    epochs.reset_counts()
    tl.pid = (2, 0, 0)
    ns["_complete"](
        None, None, None, None,
        _Ptr(slots, 0), _Ptr(epochs, 0), _Ptr(live, 0), None,
        _Ptr(gen, 0), _Ptr(consumed, 0), _Ptr(generated, 0), _Ptr(pending, 0),
        _Ptr(status, 0), _Ptr(error, 0), _Ptr(counter, 0), _Ptr(counts, 0),
        _Ptr(budget, 0), _Ptr(eos, 0), _Ptr(eos_cnt, 0),
        _Ptr(records, 0), _Ptr(frame, 0), _Ptr(seq, 0),
        V, ROWS, CS, FIELDS, False, SLOTS,
    )
    assert status.data[2] == 3 and error.data[2] == 4
    # Only the 2 matching rows (rows 0 and 3) loaded Epochs!
    assert epochs.loads == 2


def test_ast_contracts_and_zero_new_env_vars():
    # 1) _position must remain single-exit (Triton helper safety).
    lp_tree = ast.parse(LOGPROBS_PATH.read_text(encoding="utf-8"))
    pos_fn = next(
        n for n in lp_tree.body if isinstance(n, ast.FunctionDef) and n.name == "_position"
    )
    returns = [n for n in ast.walk(pos_fn) if isinstance(n, ast.Return)]
    assert len(returns) == 1

    # 2) _compact_lookup launches with num_warps=1.
    engram_src = ENGRAM_PATH.read_text(encoding="utf-8")
    assert "num_warps=1" in engram_src and "num_warps=4" not in engram_src

    # 3) PreparedSampling passes INPLACE=True consistently in warmup and launch.
    samp_src = SAMPLING_PATH.read_text(encoding="utf-8")
    assert samp_src.count("self.state.vocab_size, 1024, True)") == 2

    # 4) Zero new env vars across all 4 modified modules.
    for path in (SAMPLING_PATH, LOGPROBS_PATH, ENGRAM_PATH, NGRAM_PATH):
        src = path.read_text(encoding="utf-8")
        assert not re.findall(r"\b(?:EMBER|B12X|FLARE|IGNITION)_[A-Z0-9_]+\b", src), path.name


if __name__ == "__main__":
    tests = [
        test_scores_bit_exact_and_hbm_elision,
        test_sanitize_minp_normalize_zero_noop_hbm,
        test_admission_validate_and_copy_elision,
        test_logprobs_short_circuit_and_candidates_skip_when_counts_positive,
        test_engram_compact_lookup_and_ngram_copy_early_exits,
        test_complete_live_zero_skips_slot_epoch_scans,
        test_ast_contracts_and_zero_new_env_vars,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} PASSED")

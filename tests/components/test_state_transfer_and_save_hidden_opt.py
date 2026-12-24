# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU/TRITON_INTERPRET=1 parity and offline SM120a AOT SASS tests for
state_transfer.py (_copy_pages, _copy_rows, _validate, _validate_trailing)
and state.py (_save_hidden, _scatter_rows, _gather_rows, _request_history).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile

import pytest

from ignition.components import state, state_transfer


def _run_triton_interpret(script: str) -> None:
    env = dict(os.environ)
    env["TRITON_INTERPRET"] = "1"
    env["PYTHONPATH"] = os.getcwd() + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    res = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"TRITON_INTERPRET failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_triton_interpret_validate_and_copy_rows_exact_parity() -> None:
    """Verify _validate, _validate_trailing, and _copy_rows under TRITON_INTERPRET=1."""
    _run_triton_interpret(
        """
import torch
from ignition.components.state_transfer import (
    _COPY_BLOCK,
    _copy_rows,
    _validate,
    _validate_trailing,
)

# 1. _validate: count==0 fast path clears dirty errors; count>LIVE sets error=5;
#    count==2 validates rows 0..1 and clears rows 2..3.
LIVE, WIDTH, PAGE_TOKENS = 4, 4, 64
sources = torch.tensor([1, 3, -1, 1], dtype=torch.int64)
dests = torch.tensor([2, 4, 1, 2], dtype=torch.int64)
ops = torch.tensor([0, 0, 1, 0], dtype=torch.int32)
expected = torch.tensor([70, 64, 0, 10], dtype=torch.int64)
req_slots = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
state_rows = torch.zeros((LIVE, 8), dtype=torch.int64)
state_rows[0, 0] = 1
state_rows[1, 0] = 4
state_rows[2, 0] = 1
consumed = torch.tensor([0, 70, 0, 64, 0, 0], dtype=torch.int64)
req_counts = torch.tensor([70, 64, 0, 0], dtype=torch.int64)
mem_cap = torch.tensor([6, 8], dtype=torch.int64)
tables = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=torch.int32)

# count == 0 clears pre-dirtied errors
errors = torch.full((LIVE,), 99, dtype=torch.int32)
count = torch.tensor([0], dtype=torch.int32)
_validate[(LIVE,)](sources, dests, ops, expected, count, errors, consumed, tables, req_slots, state_rows, req_counts, 1, mem_cap, 1, WIDTH, PAGE_TOKENS, LIVE)
assert torch.equal(errors, torch.zeros(LIVE, dtype=torch.int32))

# count > LIVE -> error 5 on every row
errors.fill_(0)
count.fill_(LIVE + 1)
_validate[(LIVE,)](sources, dests, ops, expected, count, errors, consumed, tables, req_slots, state_rows, req_counts, 1, mem_cap, 1, WIDTH, PAGE_TOKENS, LIVE)
assert torch.equal(errors, torch.full((LIVE,), 5, dtype=torch.int32))

# count < 0 -> error 5 on every row
errors.fill_(0)
count.fill_(-1)
_validate[(LIVE,)](sources, dests, ops, expected, count, errors, consumed, tables, req_slots, state_rows, req_counts, 1, mem_cap, 1, WIDTH, PAGE_TOKENS, LIVE)
assert torch.equal(errors, torch.full((LIVE,), 5, dtype=torch.int32))

# count == 2: row 0 (snapshot valid), row 1 (restore valid), rows 2..3 cleared to 0
errors.fill_(77)
count.fill_(2)
_validate[(LIVE,)](sources, dests, ops, expected, count, errors, consumed, tables, req_slots, state_rows, req_counts, 1, mem_cap, 1, WIDTH, PAGE_TOKENS, LIVE)
assert torch.equal(errors, torch.zeros(LIVE, dtype=torch.int32))

# _validate_trailing: conflict when row 1 restores same trailing page as row 0
tables_t = torch.tensor([[2, 3, 0, 0], [2, 3, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=torch.int32)
expected_t = torch.tensor([66, 66, 0, 0], dtype=torch.int64)
errors_t = torch.tensor([0, 0, 9, 9], dtype=torch.int32)
_validate_trailing[(LIVE,)](sources, dests, ops, expected_t, count, errors_t, tables_t, req_slots, state_rows, WIDTH, mem_cap, PAGE_TOKENS, LIVE)
assert errors_t[0].item() == 4 and errors_t[1].item() == 4
assert errors_t[2].item() == 9 and errors_t[3].item() == 9

# 2. _copy_rows: respects count, errors, copy/reset ops, and non-aligned excluded spans
row_bytes = 2 * _COPY_BLOCK + 512
excluded = ((100, 300), (_COPY_BLOCK + 128, _COPY_BLOCK + 512))
backing = torch.full((5, row_bytes), 231, dtype=torch.uint8)
backing[1] = (torch.arange(row_bytes) % 251).to(torch.uint8)
before = backing.clone()
c_src = torch.tensor([1, -1, 1, 1], dtype=torch.int64)
c_dst = torch.tensor([2, 3, 4, 0], dtype=torch.int64)
c_op = torch.tensor([0, 1, 0, 0], dtype=torch.int32)
c_err = torch.tensor([0, 0, 2, 0], dtype=torch.int32)
c_cnt = torch.tensor([3], dtype=torch.int32)
_copy_rows[(4, 2)](backing, c_src, c_dst, c_op, c_cnt, c_err, row_bytes, _COPY_BLOCK, excluded)
exp_copy = before[1].clone()
exp_reset = torch.zeros(row_bytes, dtype=torch.uint8)
for s, e in excluded:
    exp_copy[s:e] = 231
    exp_reset[s:e] = 231
assert torch.equal(backing[2], exp_copy)
assert torch.equal(backing[3], exp_reset)
assert torch.equal(backing[4], before[4])  # suppressed by errors[2] != 0
assert torch.equal(backing[0], before[0])  # untouched because row 3 >= count
"""
    )


def test_triton_interpret_persistent_copy_pages_exact_parity() -> None:
    """Verify persistent _copy_pages across count=0, count>LIVE, aligned & unaligned pages, and draft parts."""
    _run_triton_interpret(
        """
import torch
import triton
from ignition.components.state_transfer import (
    _MAX_PAGE_CTAS,
    _MAX_PAGE_SUB_TILES,
    _PAGE_BLOCK,
    _copy_pages,
)

for page_bytes in (128, 4096, 9216, 10000):
    for draft_part in (-1, 0, 1):
        LIVE, WIDTH, PAGE_TOKENS, NUM_REGIONS = 6, 4, 64, 3
        sub_tiles = min(triton.cdiv(page_bytes, _PAGE_BLOCK), _MAX_PAGE_SUB_TILES)
        stride_per_region = page_bytes * (2 if draft_part >= 0 else 1)
        row_bytes = NUM_REGIONS * stride_per_region + 256
        backing = torch.full((10, row_bytes), 0xA5, dtype=torch.uint8)
        caches = [torch.randint(1, 250, (8, page_bytes), dtype=torch.uint8) for _ in range(NUM_REGIONS)]
        for r in range(NUM_REGIONS):
            off = r * stride_per_region
            backing[3, off : off + stride_per_region] = torch.randint(1, 250, (stride_per_region,), dtype=torch.uint8)
            backing[5, off : off + stride_per_region] = torch.randint(1, 250, (stride_per_region,), dtype=torch.uint8)
        pointers = torch.tensor(
            [[caches[r].data_ptr(), r * stride_per_region] for r in range(NUM_REGIONS)],
            dtype=torch.int64,
        )
        # Rows:
        # 0: snapshot partial (endpoint=70, logical=1; draft_part=0->0, 1->1)
        # 1: restore partial (endpoint=130, logical=2; draft_part=0->1, 1->2)
        # 2: snapshot exact boundary (endpoint=64 -> skipped for draft_part=-1 and 1, active for draft_part=0)
        # 3: reset op=1 (skipped)
        # 4: error!=0 (skipped)
        # 5: row >= count (skipped when count=5)
        sources = torch.tensor([1, 3, 2, -1, 5, 1], dtype=torch.int64)
        dests = torch.tensor([4, 6, 7, 8, 9, 8], dtype=torch.int64)
        ops = torch.tensor([0, 0, 0, 1, 0, 0], dtype=torch.int32)
        expected = torch.tensor([70, 130, 64, 70, 70, 70], dtype=torch.int64)
        errors = torch.tensor([0, 0, 0, 0, 3, 0], dtype=torch.int32)
        req_slots = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int64)
        state_rows = torch.zeros((LIVE, 8), dtype=torch.int64)
        state_rows[0, 0] = 1  # row 0 snapshot (source == state)
        state_rows[1, 0] = 6  # row 1 restore (dest == state)
        state_rows[2, 0] = 2  # row 2 snapshot
        state_rows[4, 0] = 5
        state_rows[5, 0] = 1
        tables = torch.tensor(
            [[0, 1, 2, 3], [4, 5, 6, 7], [2, 3, 4, 5], [0, 0, 0, 0], [1, 1, 1, 1], [7, 7, 7, 7]],
            dtype=torch.int32,
        )

        # First verify count == 0 leaves everything untouched
        b_zero = backing.clone()
        c_zero = [c.clone() for c in caches]
        p_zero = torch.tensor([[c_zero[r].data_ptr(), r * stride_per_region] for r in range(NUM_REGIONS)], dtype=torch.int64)
        grid_x = min(LIVE * NUM_REGIONS * sub_tiles, 7)  # force persistent multi-item striding!
        _copy_pages[(grid_x,)](
            p_zero, b_zero, tables, sources, dests, ops, expected,
            torch.tensor([0], dtype=torch.int32), errors, req_slots, state_rows,
            row_bytes, page_bytes, WIDTH, PAGE_TOKENS, _PAGE_BLOCK, LIVE, draft_part, NUM_REGIONS, sub_tiles,
        )
        assert torch.equal(b_zero, backing)
        for r in range(NUM_REGIONS):
            assert torch.equal(c_zero[r], caches[r])

        # Verify count > LIVE does not OOB and skips errored rows
        b_oob = backing.clone()
        c_oob = [c.clone() for c in caches]
        p_oob = torch.tensor([[c_oob[r].data_ptr(), r * stride_per_region] for r in range(NUM_REGIONS)], dtype=torch.int64)
        _copy_pages[(grid_x,)](
            p_oob, b_oob, tables, sources, dests, ops, expected,
            torch.tensor([LIVE + 9], dtype=torch.int32), torch.full((LIVE,), 5, dtype=torch.int32),
            req_slots, state_rows, row_bytes, page_bytes, WIDTH, PAGE_TOKENS, _PAGE_BLOCK, LIVE, draft_part, NUM_REGIONS, sub_tiles,
        )
        assert torch.equal(b_oob, backing)

        # Now run count == 5 and compare byte-for-byte with reference
        ref_b = backing.clone()
        ref_c = [c.clone() for c in caches]
        for row in range(5):
            if errors[row].item() != 0 or ops[row].item() != 0:
                continue
            ep = expected[row].item()
            logical = ep // PAGE_TOKENS
            if draft_part < 0:
                act = (ep % PAGE_TOKENS) != 0
            else:
                logical += draft_part - 1
                act = (ep > 1) and (logical >= 0) and (draft_part != 1 or (ep % PAGE_TOKENS) >= 2)
            if not act:
                continue
            slot = req_slots[row].item()
            snap = sources[row].item() == state_rows[slot, 0].item()
            page = tables[slot, logical].item()
            saved_slot = dests[row].item() if snap else sources[row].item()
            for r in range(NUM_REGIONS):
                off = r * stride_per_region + (draft_part * page_bytes if draft_part >= 0 else 0)
                if snap:
                    ref_b[saved_slot, off : off + page_bytes] = ref_c[r][page]
                else:
                    ref_c[r][page] = ref_b[saved_slot, off : off + page_bytes]

        _copy_pages[(grid_x,)](
            pointers, backing, tables, sources, dests, ops, expected,
            torch.tensor([5], dtype=torch.int32), errors, req_slots, state_rows,
            row_bytes, page_bytes, WIDTH, PAGE_TOKENS, _PAGE_BLOCK, LIVE, draft_part, NUM_REGIONS, sub_tiles,
        )
        assert torch.equal(backing, ref_b)
        for r in range(NUM_REGIONS):
            assert torch.equal(caches[r], ref_c[r])
"""
    )


def test_triton_interpret_save_hidden_scatter_gather_and_history_parity() -> None:
    """Verify tiled _save_hidden (H=5120, H=1537, H=7), _scatter_rows, _gather_rows, and _request_history."""
    _run_triton_interpret(
        """
import torch
import triton
from ignition.components.state import (
    _HIDDEN_BLOCK,
    _gather_rows,
    _request_history,
    _save_hidden,
    _scatter_rows,
)

for width in (7, 1024, 1537, 5120):
    rows = 6
    src = torch.arange(rows * width, dtype=torch.bfloat16).reshape(rows, width)
    dst = torch.full((10, width), -3.0, dtype=torch.bfloat16)
    ref = dst.clone()
    slots = torch.tensor([2, 0, -1, 5, 7, 9], dtype=torch.int64)
    active = torch.tensor([1, 1, 1, 0, 1, 1], dtype=torch.int32)
    for r in range(rows):
        if active[r].item() != 0 and slots[r].item() > 0:
            ref[slots[r].item()] = src[r]
    block = min(_HIDDEN_BLOCK, triton.next_power_of_2(width))
    _save_hidden[(rows, triton.cdiv(width, block))](
        src, dst, slots, active, src.stride(0), dst.stride(0), width, block
    )
    assert torch.equal(dst, ref)

    # _scatter_rows (with dynamic capacity & allow_zero=False/True)
    out = torch.full((10, width), -5.0, dtype=torch.bfloat16)
    out_ref = out.clone()
    cap = torch.tensor([8, 0], dtype=torch.int64)
    for r in range(rows):
        s = slots[r].item()
        if active[r].item() != 0 and 0 < s < 8:
            out_ref[s] = src[r]
    _scatter_rows[(rows, triton.cdiv(width, 1024))](
        src, slots, out, active, cap, src.stride(0), src.stride(1), out.stride(0), width, 10, 1024, True, False
    )
    assert torch.equal(out, out_ref)

    # _gather_rows
    gathered = torch.empty((3, width), dtype=torch.bfloat16)
    g_rows = torch.tensor([2, 7, 0], dtype=torch.int32)
    _gather_rows[(3, triton.cdiv(width, 1024))](
        out, g_rows, gathered, out.stride(0), gathered.stride(0), 1, width, 1024
    )
    assert torch.equal(gathered, out[g_rows])

# _request_history: snapshot & restore with count, error, and invalid row gating
counts = torch.tensor([11, 22, 33, 44], dtype=torch.int64)
history = torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=torch.int32)
saved_counts = torch.full((6,), -1, dtype=torch.int64)
saved_history = torch.full((6, 2), -1, dtype=torch.int32)
reqs = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
srcs = torch.tensor([2, 3, 4, 5], dtype=torch.int64)
dsts = torch.tensor([2, 3, 4, 5], dtype=torch.int64)
errs = torch.tensor([0, 1, 0, 0], dtype=torch.int32)
cnt = torch.tensor([3], dtype=torch.int32)
mcap = torch.tensor([6, 0], dtype=torch.int64)
_request_history[(4,)](counts, history, saved_counts, saved_history, reqs, srcs, dsts, cnt, errs, mcap, 4, 1, 1, 2, 2, True, True)
assert saved_counts[2].item() == 11 and saved_history[2].tolist() == [1, 2]
assert saved_counts[3].item() == -1  # suppressed by errs[1] != 0
assert saved_counts[4].item() == 33 and saved_history[4].tolist() == [5, 6]
assert saved_counts[5].item() == -1  # suppressed by command 3 >= count
"""
    )


@pytest.mark.skipif(
    shutil.which("ptxas") is None or shutil.which("cuobjdump") is None,
    reason="Offline SM120a ptxas/cuobjdump audit requires CUDA toolkit binaries",
)
def test_sm120a_offline_aot_zero_spill_and_early_exit() -> None:
    """Compile Triton kernels AOT for SM120a and assert 0 spills + early exit SASS."""
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    target = GPUTarget("cuda", 120, 32)

    def _audit(fn, sig, constants) -> dict[str, int]:
        src = ASTSource(fn=fn, signature=sig, constexprs=constants)
        compiled = triton.compile(
            src, target=target, options={"num_warps": 4, "enable_fp_fusion": False}
        )
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "k.ptx")
            c = os.path.join(td, "k.cubin")
            with open(p, "w") as f:
                f.write(compiled.asm["ptx"])
            res = subprocess.run(
                ["ptxas", "-v", "--gpu-name=sm_120a", p, "-o", c],
                capture_output=True,
                text=True,
                check=True,
            )
            log = res.stderr + res.stdout
            m_reg = re.search(r"Used (\d+) registers", log)
            assert m_reg is not None
            m_stk = re.search(
                r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",
                log,
            )
            stk = tuple(int(x) for x in m_stk.groups()) if m_stk else (0, 0, 0)
            sass = subprocess.run(
                ["cuobjdump", "--dump-sass", c],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            insts = [l for l in sass.splitlines() if re.match(r"^\s*/\*[0-9a-f]+\*/", l)]
            return {
                "regs": int(m_reg.group(1)),
                "stack": stk[0],
                "spill_st": stk[1],
                "spill_ld": stk[2],
                "sass": len(insts),
                "exit0": next((i for i, l in enumerate(insts) if " EXIT" in l), -1),
                "stg0": next((i for i, l in enumerate(insts) if "STG" in l), -1),
            }

    m_cp = _audit(
        state_transfer._copy_pages,
        {
            "Pointers": "*i64",
            "Backing": "*u8",
            "Tables": "*i32",
            "Sources": "*i64",
            "Destinations": "*i64",
            "Operations": "*i32",
            "Expected": "*i64",
            "Count": "*i32",
            "Errors": "*i32",
            "RequestSlots": "*i64",
            "StateRows": "*i64",
        },
        {
            "ROW_BYTES": 2097152,
            "PAGE_BYTES": 45056,
            "WIDTH": 128,
            "PAGE_TOKENS": 64,
            "BLOCK": 4096,
            "LIVE": 512,
            "DRAFT_PART": -1,
            "NUM_REGIONS": 60,
            "SUB_TILES": 4,
        },
    )
    assert (m_cp["stack"], m_cp["spill_st"], m_cp["spill_ld"]) == (0, 0, 0)
    assert 0 <= m_cp["exit0"] < m_cp["stg0"]

    m_sh = _audit(
        state._save_hidden,
        {"Source": "*bf16", "Destination": "*bf16", "Slots": "*i64", "Active": "*i32"},
        {"SS": 5120, "DS": 5120, "WIDTH": 5120, "BLOCK": 1024},
    )
    assert (m_sh["stack"], m_sh["spill_st"], m_sh["spill_ld"]) == (0, 0, 0)
    assert m_sh["regs"] <= 36
    assert m_sh["sass"] <= 80
    assert 0 <= m_sh["exit0"] < m_sh["stg0"]

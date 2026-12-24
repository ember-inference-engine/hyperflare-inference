# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from ignition.direct.packing import pack
from ignition.direct.scheduler import Lane, Layout, Request, SamplingParameters, Step
from ignition.preparation import contract as c, runtime_core_pb2 as p


@pytest.mark.parametrize("indexing,rows", [
    (p.ACTIVE_ROW, [0, 1]), (p.REQUEST_ROW, [3, 1]), (p.SUBMISSION_ROW, [0, 1]),
])
def test_dense_semantics_preserve_offsets_and_inactive_rows(indexing, rows):
    bindings = [c.binding("counts", p.PROMPT_HISTOGRAM, indexing, offset=-2, padding=19),
                c.binding("mask", p.GRAMMAR_MASK, indexing, offset=5, padding=27)]
    layout = Layout(capacity=4, max_active=4, context=512, page_tokens=128, table_width=4,
                    pages=16, snapshots=0, prefill_chunk=128, vocabulary=35, eos=(1,),
                    graphs={("init", 2, 1): "init2"}, bindings={"init2": bindings},
                    buffer_specs={"counts": (np.dtype("int32"), (4, 35)),
                                  "mask": (np.dtype("int64"), (4, 2))}, page_views={})
    prompts = [[34, 0, 34], [1] * 256 + [33]]
    lanes = []
    for slot, prompt in zip((3, 1), prompts):
        request = Request(slot, prompt, 1, SamplingParameters())
        request.slot = slot
        lanes.append(Lane(request, 0, 1))
    uploads = pack(layout, Step("init", "init2", 2, 1, lanes, 1))
    expected = []
    for name, padding in (("counts", 19), ("mask", 27)):
        dtype, (_, width) = layout.buffer_specs[name]
        data = np.full((4, width), padding, dtype=dtype)
        for row, prompt in zip(rows, prompts):
            data[row] = [prompt.count(i) - 2 for i in range(width)] if name == "counts" else 4
            if indexing != p.SUBMISSION_ROW:
                expected.append((name, row * width * dtype.itemsize, data[row].tobytes()))
        if indexing == p.SUBMISSION_ROW:
            expected.append((name, 0, data.tobytes()))
    assert uploads == expected
    assert [lane.request.prompt for lane in lanes] == prompts


@pytest.mark.parametrize("kind,expect_logprob_gates", [
    ("prefill", True),
    ("terminal_prefill", True),
    ("decode", True),
    ("speculative", True),
    ("resume", True),
    ("init", False),
    ("restore", False),
    ("snapshot", False),
])
def test_pack_emits_zeroed_logprob_gates_when_token_id_capacity_declared(kind, expect_logprob_gates):
    layout = Layout(
        capacity=4, max_active=4, context=512, page_tokens=128, table_width=4,
        pages=16, snapshots=0, prefill_chunk=128, vocabulary=35, eos=(1,),
        graphs={(kind, 2, 1): f"{kind}2"}, bindings={f"{kind}2": []},
        buffer_specs={}, page_views={}, logprob_token_id_capacity=128,
    )
    req = Request(0, [1, 2], 1, SamplingParameters())
    req.slot = 0
    uploads = pack(layout, Step(kind, f"{kind}2", 2, 1, [Lane(req, 0, 1)], 1))
    zeros = bytes(4 * 4)
    if expect_logprob_gates:
        assert uploads == [("logprob_requested", 0, zeros), ("logprob_token_id_counts", 0, zeros)]
    else:
        assert uploads == []


def test_pack_omits_logprob_gates_when_token_id_capacity_is_zero():
    layout = Layout(
        capacity=4, max_active=4, context=512, page_tokens=128, table_width=4,
        pages=16, snapshots=0, prefill_chunk=128, vocabulary=35, eos=(1,),
        graphs={("decode", 2, 1): "decode2"}, bindings={"decode2": []},
        buffer_specs={}, page_views={}, logprob_token_id_capacity=0,
    )
    req = Request(0, [1, 2], 1, SamplingParameters())
    req.slot = 0
    assert pack(layout, Step("decode", "decode2", 2, 1, [Lane(req, 0, 1)], 1)) == []

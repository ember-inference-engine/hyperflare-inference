# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Verify PreparedEngramLookup and PreparedEngramRequests release declaration storage after preparation."""

import gc
import weakref
from types import SimpleNamespace

import pytest
import torch
from b12x.sequence import engram as b12x_engram
from torch.multiprocessing.reductions import StorageWeakRef

from ignition.components import engram as core_engram
from ignition.components.engram import EngramInputs, PreparedEngramLookup, PreparedEngramRequests


def _make_inputs(tokens: int, heads: int) -> EngramInputs:
    timings = SimpleNamespace(
        timestamps=torch.zeros((2, 3), dtype=torch.int64),
        frame=torch.zeros((1,), dtype=torch.int32),
    )
    return EngramInputs(
        weights=torch.zeros((tokens * heads, 256), dtype=torch.uint8),
        scales=torch.zeros((tokens * heads, 8), dtype=torch.uint8),
        hashes=torch.full((tokens, heads), -1, dtype=torch.int64),
        ready=SimpleNamespace(cuda_event=12345),
        timings=timings,
        interval=0,
    )


class _FakePlan:
    def __init__(self, handle: int):
        self.handle = handle
        self._prepared = None

    @property
    def prepared(self):
        return self._prepared

    def request(self, *, name, prepare_call, **kwargs):
        return SimpleNamespace(name=name, plan=self, prepare_call=prepare_call, **kwargs)


class _FakeSession:
    """Minimal preparation session mirroring b12x publication and request cleanup."""

    def __init__(self):
        self._recorded = []

    def declare(self, requests):
        self._recorded.extend(requests)

    def prepare_all(self, state_factory):
        requests = tuple(self._recorded)
        self._recorded.clear()
        for request in requests:
            state = state_factory(request)
            call = request.prepare_call(state)
            call.invoke()
            request.plan._prepared = SimpleNamespace(
                state=state,
                owners=tuple(call.owners),
            )
            del call


def test_prepared_engram_lookup_releases_declarations_after_preparation(monkeypatch):
    geometry = b12x_engram.build_geometry(layer_ids=(1,), base_table_size=101, compressed_vocab_size=32)
    token_map = tuple(range(32))
    tokens = 16
    session = _FakeSession()

    monkeypatch.setattr(core_engram.engram, "Caps", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(core_engram.engram, "plan", lambda caps, **kw: _FakePlan(handle=88))
    monkeypatch.setattr(core_engram, "declare", lambda sess, reqs: sess.declare(reqs))

    inputs = _make_inputs(tokens, heads=24)
    inputs_weight_storage = StorageWeakRef(inputs.weights.untyped_storage())
    inputs_scale_storage = StorageWeakRef(inputs.scales.untyped_storage())
    inputs_hash_storage = StorageWeakRef(inputs.hashes.untyped_storage())

    def build():
        output = torch.empty((tokens, 24 * 256), dtype=torch.bfloat16)
        count = torch.tensor([tokens], dtype=torch.int32)
        expected_ptrs = (
            inputs.weights.data_ptr(),
            inputs.scales.data_ptr(),
            inputs.hashes.data_ptr(),
            count.data_ptr(),
            output.data_ptr(),
        )
        lookup = PreparedEngramLookup(
            inputs,
            output,
            count,
            layer=1,
            token_map=token_map,
            geometry=geometry,
            session=session,
            name="engram_lookup_layer1",
        ).functional(session=session)
        return (
            lookup,
            weakref.ref(output),
            weakref.ref(count),
            StorageWeakRef(output.untyped_storage()),
            StorageWeakRef(count.untyped_storage()),
            expected_ptrs,
        )

    lookup, output_ref, count_ref, output_storage, count_storage, expected_ptrs = build()
    gc.collect()

    # The recorded prepare_call closure keeps binding alive until preparation runs.
    assert not output_storage.expired()
    assert not count_storage.expired()

    primed = []

    class _FakeLookupState:
        def run_lookup(self, binding, prepared, *, clear_tail):
            primed.append((
                (
                    binding.weight.data_ptr(),
                    binding.scale_bytes.data_ptr(),
                    binding.hash_ids.data_ptr(),
                    binding.num_tokens.data_ptr(),
                    binding.out.data_ptr(),
                ),
                prepared,
                clear_tail,
            ))
            return binding.out

    session.prepare_all(lambda _req: _FakeLookupState())
    gc.collect()

    assert primed == [(expected_ptrs, tokens, True)]
    assert output_storage.expired(), "lookup declaration output storage remained alive after preparation"
    assert count_storage.expired(), "lookup declaration count storage remained alive after preparation"
    assert output_ref() is None
    assert count_ref() is None
    assert lookup.plan.prepared.owners == (inputs,)
    assert not inputs_weight_storage.expired()
    assert not inputs_scale_storage.expired()
    assert not inputs_hash_storage.expired()


@pytest.mark.parametrize("compact", [False, True])
def test_prepared_engram_requests_releases_declarations_after_preparation(monkeypatch, compact):
    geometry = b12x_engram.build_geometry(layer_ids=(1,), base_table_size=101, compressed_vocab_size=32)
    token_map = tuple(range(32))
    tokens = 16
    local_heads = 6 if compact else 24
    head_indices = (0, 4, 8, 12, 16, 20) if compact else None
    session = _FakeSession()

    monkeypatch.setattr(core_engram.engram, "Caps", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(core_engram.engram, "plan", lambda caps, **kw: _FakePlan(handle=77))
    monkeypatch.setattr(core_engram, "declare", lambda sess, reqs: sess.declare(reqs))

    inputs = _make_inputs(tokens, heads=local_heads)
    inputs_hash_storage = StorageWeakRef(inputs.hashes.untyped_storage())
    mailbox = torch.full((tokens * local_heads + 1,), -1, dtype=torch.int64)
    sequence = torch.tensor([1], dtype=torch.int64)

    def build():
        token_ids = torch.zeros(tokens, dtype=torch.int64)
        starts = torch.tensor([0, tokens], dtype=torch.int32)
        history = torch.zeros((1, 3), dtype=torch.int64)
        counts = torch.tensor([tokens, 1], dtype=torch.int32)
        req = PreparedEngramRequests(
            inputs,
            token_ids,
            starts,
            history,
            counts,
            mailbox,
            sequence,
            layer=1,
            token_map=token_map,
            geometry=geometry,
            session=session,
            name=f"engram_requests_compact_{compact}",
            head_indices=head_indices,
        )
        expected_ptrs = tuple(tensor.data_ptr() for tensor in req.args[:-1])
        storage_refs = {
            "token_ids": StorageWeakRef(token_ids.untyped_storage()),
            "starts": StorageWeakRef(starts.untyped_storage()),
            "history": StorageWeakRef(history.untyped_storage()),
            "counts": StorageWeakRef(counts.untyped_storage()),
            "mask": StorageWeakRef(req.mask.untyped_storage()),
            "slots": StorageWeakRef(req.slots.untyped_storage()),
            "compressed": StorageWeakRef(req.compressed.untyped_storage()),
            "requests": StorageWeakRef(req.requests.untyped_storage()),
        }
        tensor_refs = {
            "token_ids": weakref.ref(token_ids),
            "starts": weakref.ref(starts),
            "history": weakref.ref(history),
            "mask": weakref.ref(req.mask),
            "slots": weakref.ref(req.slots),
            "compressed": weakref.ref(req.compressed),
            "requests": weakref.ref(req.requests),
        }
        if compact:
            storage_refs["full_hashes"] = StorageWeakRef(req.full_hashes.untyped_storage())
            tensor_refs["full_hashes"] = weakref.ref(req.full_hashes)
        req.functional()
        return req, storage_refs, tensor_refs, expected_ptrs

    req, storage_refs, tensor_refs, expected_ptrs = build()
    gc.collect()

    # The recorded prepare_call closure keeps binding alive until preparation runs.
    for label, ref in storage_refs.items():
        assert not ref.expired(), f"{label} storage expired before preparation"

    primed = []

    class _FakeHashState:
        def run(self, binding, prepared):
            fields = (
                "token_ids",
                "token_mask",
                "query_start_loc",
                "request_slots",
                "committed_history",
                "num_seqs",
                "num_tokens",
                "hash_ids",
                "compressed",
                "request_ids",
            )
            primed.append((tuple(getattr(binding, f).data_ptr() for f in fields), prepared))
            return binding.hash_ids

    session.prepare_all(lambda _req: _FakeHashState())
    gc.collect()

    assert primed == [(expected_ptrs, tokens)]
    for label, ref in storage_refs.items():
        assert ref.expired(), f"{label} storage remained alive after preparation"
    for label, ref in tensor_refs.items():
        assert ref() is None, f"{label} tensor remained alive after preparation"
    assert req.plan.prepared.owners == ()
    assert not inputs_hash_storage.expired()

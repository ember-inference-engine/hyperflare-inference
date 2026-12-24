# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Reuse computed opaque operands before enforcing their exact layouts."""

from . import _replace


def _count_fx_occurrences(structure, target):
    import torch

    count = 0

    def visit(node):
        nonlocal count
        if node is target:
            count += 1
        return node

    torch.fx.node.map_arg(structure, visit)
    return count


def _fx_user_aliases(user, parent):
    import operator
    import torch

    if user.target is operator.getitem:
        return bool(user.args) and user.args[0] is parent
    if not isinstance(user.target, torch._ops.OpOverload):
        return False
    if user.target in (
        torch.ops.aten._unsafe_view.default,
        torch.ops.aten.lift.default,
        torch.ops.aten.broadcast_tensors.default,
    ):
        return _count_fx_occurrences(user.args[:1], parent) > 0
    schema = user.target._schema
    if not any(ret.alias_info is not None for ret in schema.returns):
        return False
    for idx, schema_arg in enumerate(schema.arguments):
        if schema_arg.alias_info is None:
            continue
        value = user.args[idx] if idx < len(user.args) else user.kwargs.get(schema_arg.name)
        if _count_fx_occurrences(value, parent) > 0:
            return True
    return False


def _can_alias_via_reinterpret_view(arg, target, exact_strides):
    """Check symbolically whether realizing target lets require_strides alias arg cleanly."""
    import torch
    from torch._inductor import dependencies, ir
    from torch._inductor.utils import sympy_dot
    from torch._inductor.virtualized import V

    device = target.get_device()
    if device is None:
        return False
    base_size = target.get_size()
    base_layout = ir.FlexibleLayout(
        device=device,
        dtype=target.get_dtype(),
        size=base_size,
        is_pinned=False,
    )
    origin = target.data.get_origin_node()
    origin_val = origin.meta.get("val") if origin is not None else None
    is_channels_last = isinstance(
        origin_val, torch.Tensor
    ) and ir.is_contiguous_for_memory_format_or_false(
        origin_val, memory_format=torch.channels_last
    )
    is_channels_last_3d = isinstance(
        origin_val, torch.Tensor
    ) and ir.is_contiguous_for_memory_format_or_false(
        origin_val, memory_format=torch.channels_last_3d
    )
    try:
        # Mirror ExternKernel.convert_to_reinterpret_view's layout freeze rule without realizing target.
        if is_channels_last or is_channels_last_3d:
            expected_rank = 4 if is_channels_last else 5
            if len(base_size) != origin_val.ndim or len(base_size) != expected_rank:
                return False
            fixed_base = base_layout.as_same_order(ir.make_channels_last_strides_for(base_size))
        else:
            fixed_base = base_layout.as_fixed()
        index_args, var_ranges = dependencies.index_vars_squeeze(arg.get_size(), prefix="r")
        range_vars = index_args[0]
        reindexed = range_vars
        view = arg.data
        while isinstance(view, ir.BaseView):
            if isinstance(view, ir.ReinterpretView):
                return False
            reindexed = view.make_reindexer()(reindexed)
            view = view.data
        index = fixed_base.make_indexer()(reindexed)
        index = V.graph.sizevars.simplify_with_ranges(index, var_ranges)
        strides = V.graph.sizevars.stride_vars(index, range_vars)
        offset = V.graph.sizevars.offset_var(index, range_vars)
    except NotImplementedError:
        return False

    if index != sympy_dot(range_vars, strides) + offset:
        return False
    if len(strides) != len(exact_strides):
        return False
    return ir.significant_strides_equal(exact_strides, strides, arg.get_size())


def _materialized_storage_span_bytes(size, strides, itemsize, sizevars):
    """Materialized byte span required for a tensor of `size` and `strides`, or None if non-static.

    Matches storage-span arithmetic in ``ignition/preparation/compilation.py`` while excluding
    stride-0 broadcast dimensions so expanded slices do not appear full-sized.
    """
    import sympy

    if len(size) != len(strides):
        return None
    zero = sympy.Integer(0)
    one = sympy.Integer(1)
    if any(sizevars.statically_known_leq(sz, zero) for sz in size):
        return zero
    if not all(sizevars.statically_known_leq(one, sz) for sz in size):
        return None
    span = one
    for sz, st in zip(size, strides):
        if sizevars.statically_known_leq(sz, one):
            continue
        if sizevars.statically_known_leq(st, zero) and sizevars.statically_known_leq(zero, st):
            continue
        if not sizevars.statically_known_leq(zero, st):
            return None
        span = span + (sz - one) * st
    return span * itemsize


def _has_shared_or_mutated_storage_call(target, current_node):
    """Whether multiple flare::storage_call operands share target's base, or one mutates it."""
    import torch

    origin = target.data.get_origin_node()
    if origin is None:
        return False

    aliases = {origin}
    work = [origin]
    storage_call_uses = 0
    while work:
        fx_node = work.pop()
        for user in fx_node.users:
            if (
                isinstance(user.target, torch._ops.OpOverload)
                and user.target.name() == "flare::storage_call"
            ):
                if user.graph is current_node.graph and user < current_node:
                    continue
                reads = user.args[0] if len(user.args) > 0 else user.kwargs.get("reads")
                writes = user.args[1] if len(user.args) > 1 else user.kwargs.get("writes")
                if _count_fx_occurrences(writes, fx_node) > 0:
                    return True
                storage_call_uses += _count_fx_occurrences(reads, fx_node)
                if storage_call_uses > 1:
                    return True
            elif _fx_user_aliases(user, fx_node) and user not in aliases:
                aliases.add(user)
                work.append(user)
    return False


def _constrain_storage_call_view(arg, fake_arg, node):
    import torch
    from torch._inductor import ir
    from torch._inductor.virtualized import V

    # Match ExternKernel.require_strides: unwrap_view() stops at any nested TensorBox,
    # so only StorageBox(Pointwise) or a single TensorBox(StorageBox(Pointwise)) can alias.
    unwrap = arg.unwrap_view()
    target = unwrap.data if isinstance(unwrap, ir.TensorBox) else unwrap
    if isinstance(target, ir.StorageBox) and isinstance(target.data, ir.Pointwise):
        exact_strides = [
            s.node.expr if isinstance(s, torch.SymInt) else s
            for s in fake_arg.stride()
        ]
        if _can_alias_via_reinterpret_view(arg, target, exact_strides):
            base_span = target.get_numel() * target.get_dtype().itemsize
            view_span = _materialized_storage_span_bytes(
                arg.get_size(), exact_strides, arg.get_dtype().itemsize, V.graph.sizevars
            )
            non_shrinking = (
                view_span is not None
                and V.graph.sizevars.statically_known_leq(base_span, view_span)
            )
            if non_shrinking or _has_shared_or_mutated_storage_call(target, node):
                target.realize()

    return ir.ExternKernel.require_exact_strides(arg, fake_arg.stride())


def replacements():
    from torch._inductor import lowering

    constrain = _replace(lowering.constrain_to_fake_tensor, ((
        (
            "    if isinstance(arg, ir.IRNode):\n"
            "        return ir.ExternKernel.require_exact_strides(arg, fake_arg.stride())\n"
        ),
        (
            "    if isinstance(arg, ir.IRNode):\n"
            "        if isinstance(arg, ir.TensorBox):\n"
            "            node = V.graph.current_node\n"
            "            if (node is not None and isinstance(node.target, torch._ops.OpOverload)\n"
            "                    and node.target.name() == 'flare::storage_call'):\n"
            "                if isinstance(arg.data, ir.StorageBox) and isinstance(arg.data.data, ir.Pointwise):\n"
            "                    arg.realize()\n"
            "                elif isinstance(arg.data, ir.BaseView) and not isinstance(arg.data, ir.ReinterpretView):\n"
            "                    from ignition.runtime_patches.operator_layouts import _constrain_storage_call_view\n"
            "                    return _constrain_storage_call_view(arg, fake_arg, node)\n"
            "        return ir.ExternKernel.require_exact_strides(arg, fake_arg.stride())\n"
        ),
    ),), allow_applied=True)
    return [(lowering, 'constrain_to_fake_tensor', constrain)]

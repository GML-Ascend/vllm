# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Filter out non-local expert weights during loading to avoid redundant I/O.

In DP+EP deployments each rank only needs its own expert shard.  Skipping
non-local expert tensors *before* they are read from disk eliminates the
majority of storage I/O for MoE models (experts typically account for
~85-90 % of total weight bytes).
"""

import regex as re

LocalExpertIds = set[int] | dict[int, set[int]]

# Matches per-expert weight names like ".experts.42.gate_proj.weight".
# Does NOT match 3D fused-expert names like ".experts.gate_proj.weight"
# (no numeric id) — those are intentionally left unfiltered so the full
# tensor is loaded and sliced later by RoutedExperts.weight_loader.
_EXPERT_ID_RE = re.compile(r"\.experts\.(\d+)\.")

# Restrict layer-specific filtering to decoder weights. A draft model in
# the same checkpoint can reuse layer numbers under a different prefix.
_LAYER_EXPERT_RE = re.compile(
    r"(?:model\.)?(?:language_model\.(?:model\.)?)?layers\.(\d+)\."
    r"(?:(?:mlp|block_sparse_moe)\.)?experts\.(\d+)\."
)


def get_layer_expert_ids(model: object, num_experts: int) -> dict[int, set[int]] | None:
    """Snapshot the model's rank-local logical expert IDs by checkpoint layer."""
    get_ids = getattr(model, "get_local_expert_ids_by_layer", None)
    if get_ids is None:
        return None
    by_layer = get_ids()
    if by_layer is None:
        return None
    if not isinstance(by_layer, dict):
        raise ValueError("get_local_expert_ids_by_layer must return a dict or None")
    result: dict[int, set[int]] = {}
    for layer, ids in by_layer.items():
        if type(layer) is not int or layer < 0:
            raise ValueError(f"Invalid checkpoint layer index: {layer!r}")
        if not isinstance(ids, set) or any(
            type(e) is not int or not 0 <= e < num_experts for e in ids
        ):
            raise ValueError(f"Invalid local expert IDs for layer {layer}: {ids!r}")
        result[layer] = ids.copy()
    return result


def parse_expert_id(weight_name: str) -> int | None:
    """Return the expert id embedded in *weight_name*, or ``None`` if it is
    not an per-expert weight.

    Returns ``None`` for dense weights (attention, layernorm, embedding),
    shared experts, and 3D fused-expert tensors where all experts are stored
    in a single tensor without a numeric expert id in the name."""
    m = _EXPERT_ID_RE.search(weight_name)
    return int(m.group(1)) if m else None


def compute_local_expert_ids(
    num_experts: int,
    ep_size: int,
    ep_rank: int,
    placement: str = "linear",
) -> set[int] | None:
    """Compute the set of global expert ids owned by *ep_rank*.

    Returns ``None`` when EP is not active (``ep_size <= 1``), meaning all
    experts are local and no filtering should be performed.

    The distribution logic mirrors
    :func:`vllm.model_executor.layers.fused_moe.layer.determine_expert_map`.

    Args:
        num_experts: Total number of experts in the layer.
        ep_size: Expert parallel world size.
        ep_rank: Rank whose local expert ids are computed.
        placement: ``"linear"`` for contiguous assignment,
            ``"round_robin"`` for interleaved assignment.

    """
    if ep_size <= 1:
        return None

    if placement == "linear":
        base = num_experts // ep_size
        remainder = num_experts % ep_size
        start = ep_rank * base + min(ep_rank, remainder)
        local_count = base + (1 if ep_rank < remainder else 0)
        return set(range(start, start + local_count))
    elif placement == "round_robin":
        return set(range(ep_rank, num_experts, ep_size))
    else:
        raise ValueError(f"Unknown expert placement strategy: {placement}")


def compute_eplb_local_expert_ids(
    num_experts: int,
    num_redundant_experts: int,
    ep_size: int,
    ep_rank: int,
) -> set[int] | None:
    """Compute the logical expert ids *ep_rank* must load when EPLB is on.

    EPLB splits ``num_experts + num_redundant_experts`` physical slots
    linearly across ranks and fills each from the initial physical-to-logical
    map, so redundant slots can need experts from other ranks' shards.
    Rebalancing later moves weights GPU-to-GPU, so loading only has to
    satisfy the initial map.

    Returns ``None`` when EP is not active (``ep_size <= 1``).
    """
    # Lazy: this module is imported by weight_utils. The map comes from
    # EplbState so the filter and the weight loader always agree.
    from vllm.distributed.eplb.eplb_state import EplbState

    local_physical = compute_local_expert_ids(
        num_experts + num_redundant_experts,
        ep_size,
        ep_rank,
        placement="linear",
    )
    if local_physical is None:
        return None
    initial_map = EplbState.build_initial_global_physical_to_logical_map(
        num_experts, num_redundant_experts
    )
    return {initial_map[p] for p in local_physical}


def should_skip_weight(
    weight_name: str,
    local_expert_ids: LocalExpertIds | None,
) -> bool:
    """Return ``True`` if *weight_name* is an expert weight that does not
    belong to the local rank and should be skipped during loading."""
    if local_expert_ids is None:
        return False
    # Only skip heavy weight tensors, never scale/metadata tensors.
    # Scale tensors are tiny and some backends need them from ALL experts
    # (e.g. FlashInfer NVFP4 computes a global max of activation scales).
    if not weight_name.endswith((".weight", ".weight_packed")):
        return False
    if isinstance(local_expert_ids, dict):
        match = _LAYER_EXPERT_RE.match(weight_name)
        if match is None:
            return False
        # Unknown layers may belong to a separate draft or auxiliary model.
        local = local_expert_ids.get(int(match[1]))
        return local is not None and int(match[2]) not in local
    eid = parse_expert_id(weight_name)
    return eid is not None and eid not in local_expert_ids

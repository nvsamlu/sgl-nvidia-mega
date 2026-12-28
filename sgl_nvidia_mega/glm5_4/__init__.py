# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""GLM-5.4 (``glm_loop``, MXFP8) megakernel: work in progress (campaign branch ``glm54``).

GLM-5.4 is GLM-5.3's DSA/MLA MoE backbone (identical shapes) run as a LoopLM: 78 physical layers executed as 106
effective slots (prelude 26 | loop 28 x 2 cycles | coda 24). A cycle-1 slot shares every parameter with its cycle-0
twin, runs no indexer (it attends the twin's Top-K) and reads two KV banks in one softmax: the twin's KV at that Top-K
(prefix bank) and its own KV over a causal window of ``loop_swa_window`` tokens (current bank). The entries of the
loop cycles and of the coda blend the cycle output into its input with a per-token damp gate. Weights are MXFP8 (e4m3,
one ue8m0 scale per 1 x 32); embeddings, LM head, router, norms, the indexer's weights_proj, the MTP eh_proj and the
damp gates are BF16. Positions are interleaved MRoPE.

The design and the staged plan: ``work/mk/DESIGN.md`` of the campaign (not part of this package).
"""

from __future__ import annotations

from typing import Tuple

MODEL_TYPE = "glm_loop"
HIDDEN = 6144

# GLM-5.4's text-config values the kernels are built for (the GLM-5.3 shapes plus the loop layout)
HF_CONFIG = dict(
    hidden_size=HIDDEN,
    num_attention_heads=64,
    q_lora_rank=2048,
    kv_lora_rank=512,
    qk_rope_head_dim=64,
    qk_nope_head_dim=192,
    v_head_dim=256,
    index_n_heads=32,
    index_head_dim=128,
    index_topk=2048,
    n_routed_experts=256,
    num_experts_per_tok=8,
    n_shared_experts=1,
    n_group=1,
    topk_group=1,
    norm_topk_prob=True,
    scoring_func="sigmoid",
    topk_method="noaux_tc",
    routed_scaling_factor=2.5,
    moe_intermediate_size=2048,
    intermediate_size=12288,
    first_k_dense_replace=3,
    loop_prelude_layers=26,
    loop_layers=28,
    loop_cycles=2,
    loop_coda_layers=24,
    loop_swa_window=128,
)
# The checkpoint's quantization the kernels read
QUANT = dict(quant_method="mxfp8", fmt="e4m3", scale_fmt="ue8m0", weight_block_size=(1, 32))

PRELUDE = HF_CONFIG["loop_prelude_layers"]
LOOP = HF_CONFIG["loop_layers"]
CYCLES = HF_CONFIG["loop_cycles"]
CODA = HF_CONFIG["loop_coda_layers"]
PHYSICAL_LAYERS = PRELUDE + LOOP + CODA  # 78
EFFECTIVE_LAYERS = PRELUDE + CYCLES * LOOP + CODA  # 106
FIRST_CODA_SLOT = PRELUDE + CYCLES * LOOP  # 82


def physical_of(slot: int) -> int:
    """The checkpoint layer whose parameters effective ``slot`` runs (SGLang's ``effective_to_physical``)."""
    if slot < PRELUDE:
        return slot
    if slot < FIRST_CODA_SLOT:
        return PRELUDE + (slot - PRELUDE) % LOOP
    return slot - (CYCLES - 1) * LOOP


def cycle_of(slot: int) -> int:
    """The loop cycle of ``slot`` (-1 outside the loop region)."""
    if PRELUDE <= slot < FIRST_CODA_SLOT:
        return (slot - PRELUDE) // LOOP
    return -1


def cycle0_twin(slot: int) -> int:
    """The cycle-0 slot whose Top-K and KV a later-cycle ``slot`` attends (``slot`` itself otherwise)."""
    if cycle_of(slot) > 0:
        return PRELUDE + (slot - PRELUDE) % LOOP
    return slot


def region_entries() -> Tuple[int, ...]:
    """Slots that commit the previous region with the damp blend (cycle starts and the coda): 26, 54, 82."""
    return tuple(PRELUDE + c * LOOP for c in range(CYCLES)) + (FIRST_CODA_SLOT,)


def full_indexer_slots(indexer_types) -> Tuple[int, ...]:
    """Slots that run the indexer: the checkpoint's ``full`` layers outside the later cycles (21 for GLM-5.4)."""
    return tuple(
        s
        for s in range(EFFECTIVE_LAYERS)
        if cycle_of(s) <= 0 and indexer_types[physical_of(s)] == "full"
    )


def is_dense(slot: int) -> bool:
    return physical_of(slot) < HF_CONFIG["first_k_dense_replace"]

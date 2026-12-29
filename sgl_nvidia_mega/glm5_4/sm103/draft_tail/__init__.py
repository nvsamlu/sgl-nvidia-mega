# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 MTP draft tail (mtpk-1 b1): one kernel per draft step for the vocab-sharded LM-head GEMV, the exact
draft sampler (argmax, or per-shard Gumbel-max at temperature T), the cross-rank (key, tag) exchange and the commit of
the drafted token."""

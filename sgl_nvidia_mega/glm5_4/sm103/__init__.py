# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CuTe DSL kernels for GLM-5.4 (glm_loop) MXFP8 decode and MTP verify on SM103 (GB300).

Kernels only, as in glm5_3/sm103: the plugin glue owns buffers and dispatch. Nothing here is registered with
SGLang yet (see work/mk/DESIGN.md for the staged plan)."""

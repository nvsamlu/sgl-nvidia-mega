// GLM-5.4 (glm_loop) back-unit attention at TP8 / TP4: sparse MLA flash decode over the FP8
// top-2048 rows of the prefix bank, plus (kDual, cycle-1 loop slots) the 128-token window of the
// current bank in the same softmax; with the v_b (W_UV) fold and an MXFP8 o_proj-input epilogue.
//
// Derived from GLM-5.3's one-tile kernel (sgl_nvidia_mega/glm5_3/ll/csrc/attention/
// glm_sparse_mla_fd_one_tile.cuh, itself adapted from TensorRT-LLM, Apache-2.0) with stock-SGLang
// numerics: a BF16 query (converted exactly to FP16 for the MMA), P in FP16 (no e4m3 rounding),
// FP32 accumulation and merge. The MXFP8 epilogue follows SGLang's bf16_bmm_small_m_mxfp8:
// UE8M0 scale from the FP32 amax of each 32-wide group, satfinite RN e4m3, FlashInfer 128x4
// swizzled scales.
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "attention/glm_sparse_mla_fd_common.cuh"

namespace sglang {

namespace glm54_back_attn {

using namespace glm_ll_sparse_mla_fd;

// Dual bank: 8 window keys per CTA (16 x 8 = 128), one extra m16 key tile (8 live + 8 zero rows)
// owned by warp 0 for QK and shared by every warp's P.V as one k16 step.
inline constexpr int kWindow = 128;
inline constexpr int kWindowPerCta = kWindow / kSplits;
static_assert(kWindowPerCta == 8, "half an m16 key tile of window keys per CTA");

template <bool kDual>
inline constexpr int kKeysTile = kDual ? kKeysPerCta + 16 : kKeysPerCta;
template <bool kDual>
inline constexpr int kPRow = kDual ? kKeysPerCta + 16 + 8 : kKeysPerCta + 8;

/// \brief Shared-memory layout of one CTA.
template <int kHeads, bool kDual>
struct Layout {
  static_assert(kHeads == 8 || kHeads == 16, "8 or 16 query heads (one or two n8 MMA tiles)");
  static constexpr int kHeadTiles = kHeads / 8;
  static constexpr int kKTile = 0;
  static constexpr int kQTile = kKTile + kKeysTile<kDual> * kKRowBytes;
  static constexpr int kPTile = kQTile + kHeads * kQRowHalves * 2;
  static constexpr int kRecv = kPTile + kHeads * kPRow<kDual> * 2;
  static constexpr int kRecvStats = kRecv + kSplits * kHeads * kDimsPerCta * 4;
  static constexpr int kRedMax = kRecvStats + 2 * kHeads * kSplits * 4;
  static constexpr int kRedSum = kRedMax + kWarps * kHeads * 4;
  static constexpr int kBarriers = kRedSum + kWarps * kHeads * 4;
  static constexpr int kBytes = kBarriers + (kWarps + 1) * 8;
  static constexpr uint32_t kRecvBytes = kSplits * (kHeads * kDimsPerCta + 2 * kHeads) * 4;
  // BF16 query: 16 B chunks of 8 values.
  static constexpr int kQChunks = kHeads * kHeadDimQk / 8;
  static constexpr int kQChunksPerThread = (kQChunks + kThreads - 1) / kThreads;
  static constexpr int kStatsPerThread = 2 * kHeads * kSplits / kThreads;
  static constexpr int kMergeHeadsPerWarp = kHeads / kWarps;

  static_assert(kQTile % 16 == 0 && kPTile % 16 == 0 && kRecv % 16 == 0, "16 B aligned tiles");
  static_assert(kBarriers % 8 == 0, "mbarrier alignment");
  static_assert(kStatsPerThread * kThreads == 2 * kHeads * kSplits, "whole statistics stores per thread");
  static_assert(kMergeHeadsPerWarp * kWarps == kHeads, "merge: whole heads per warp, one lane per dim");
  static_assert(kBytes <= 227 * 1024, "shared memory per CTA");
};

inline constexpr int kVHeadDim = 256;
inline constexpr int kVPerCta = kVHeadDim / kSplits;
inline constexpr int kVbRowCopyBytes = kHeadDimV * 2;
inline constexpr int kVbRowBytes = kVbRowCopyBytes + 16;
inline constexpr int kVbSliceBytes = kVPerCta * kVbRowBytes;
inline constexpr int kVbKSteps = kHeadDimV / 16;
static_assert(kVPerCta == 16, "one m16 row tile of v per head and CTA");

/// \brief The base layout, the v_b slices of heads 0 .. kHeads - 2, the fold's barriers and
/// the MXFP8 epilogue's pair-amax exchange.
template <int kHeads, bool kDual>
struct FoldLayout {
  using Base = Layout<kHeads, kDual>;
  static constexpr int kEarlyHeads = kHeads - 1;
  static constexpr int kVb = (Base::kBytes + 127) / 128 * 128;
  static constexpr int kVbLate = Base::kKTile;
  static constexpr int kGatheredO = Base::kQTile;
  // mbarriers: early v_b slices, the last head's slice, the gathered output, the partner's amax.
  static constexpr int kBarriers = kVb + kEarlyHeads * kVbSliceBytes;
  static constexpr int kAmax = kBarriers + 4 * 8;
  static constexpr int kBytes = kAmax + kHeads * 4;
  static constexpr int kEarlyCopies = kEarlyHeads * kVPerCta;
  static constexpr uint32_t kEarlyVbBytes = kEarlyCopies * kVbRowCopyBytes;
  static constexpr uint32_t kLateVbBytes = kVPerCta * kVbRowCopyBytes;
  static constexpr uint32_t kGatheredOBytes = kHeads * kHeadDimV * 2;

  static_assert(kGatheredOBytes <= kHeads * kQRowHalves * 2, "the gathered output fits on the query tile");
  static_assert(kVbSliceBytes <= kKeysPerCta * kKRowBytes, "the last head's slice fits on the K rows");
  static_assert(kEarlyCopies <= kThreads, "one early v_b row copy per thread");
  static_assert(kVb % 128 == 0 && kBarriers % 8 == 0, "alignment");
  static_assert(kBytes <= 227 * 1024, "shared memory per CTA");
};

struct Params {
  const __nv_bfloat16* q;       // absorbed nope [rows, HT, >= 512] bf16 (strided)
  const __nv_bfloat16* q_rope;  // rope [rows, HT, >= 64] bf16 (strided; may alias q + 512)
  int64_t q_row_stride;         // elements
  int64_t q_head_stride;
  int64_t rope_row_stride;
  int64_t rope_head_stride;
  const uint8_t* kv;        // prefix bank [num_slots, 576] e4m3
  const int32_t* indices;   // [rows, indices_stride]; < 0 or >= num_slots masks
  const int32_t* seq_lens;  // [>= rows]
  __nv_bfloat16* out;       // [rows, HT, 512]; with the fold [rows, out_stride] (may be null with kMxOut)
  int64_t indices_stride;
  int64_t num_slots;
  float scale_log2;
  float out_scale;
  const __nv_bfloat16* vb_proj;  // [HT, 256, 512]
  int64_t out_stride;
  // kDual: the current bank [num_slots_b, 576] e4m3 and its window slots [rows, idx_b_stride] (128 used).
  const uint8_t* kv_b;
  const int32_t* idx_b;
  int64_t idx_b_stride;
  int64_t num_slots_b;
  // kMxOut: e4m3 o_proj input [rows, q_out_stride] and its 128x4 swizzled UE8M0 scales.
  uint8_t* q_out;
  uint8_t* sf_out;
  int64_t q_out_stride;
  int64_t sf_col_blocks;
  // Query heads = head_groups x kHeads; cluster y = row * head_groups + group (heads [group * kHeads, +kHeads)).
  int head_groups;
  // kFlagWait: the front's handoff counters instead of griddepcontrol.wait: hand[h] >= hand_head_target for each of
  // this cluster's heads (absorb tiles + q_pe), hand[kHandKv] >= hand_kv_target (KV rows written); every CTA then
  // counts hand[kHandDone] and the last one resets hand[0 .. kHandDone] for the next launch.
  uint32_t* hand;
  uint32_t hand_head_target;
  uint32_t hand_kv_target;
  // Bench only (null in service): per CTA u64 globaltimer [entry, inputs released, body done, exit].
  uint64_t* dbg;
};

inline constexpr int kHandHeads = 64;
inline constexpr int kHandKv = kHandHeads;
inline constexpr int kHandDone = kHandHeads + 1;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)

SGL_DEVICE void ldmatrix_x2_trans(uint32_t (&r)[2], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(addr));
}

SGL_DEVICE uint64_t globaltimer_ns() {
  uint64_t t;
  asm volatile("mov.u64 %0, %globaltimer;\n" : "=l"(t));
  return t;
}

SGL_DEVICE void prefetch_l2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(src), "r"(bytes) : "memory");
}

SGL_DEVICE uint32_t ld_acquire_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}

SGL_DEVICE uint32_t atom_add_acq_rel_u32(uint32_t* p, uint32_t x) {
  uint32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;\n" : "=r"(old) : "l"(p), "r"(x) : "memory");
  return old;
}

SGL_DEVICE void st_relaxed_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}

SGL_DEVICE void spin_at_least(const uint32_t* p, uint32_t target) {
  const uint64_t t0 = globaltimer_ns();
  while (ld_acquire_u32(p) < target) {
    if (globaltimer_ns() - t0 > 2000000000ull) __trap();
  }
}

SGL_DEVICE uint32_t bf16x2_to_half2(uint32_t w) {
  float lo = __uint_as_float(w << 16);
  float hi = __uint_as_float(w & 0xffff0000U);
  // Exact in FP16's normal range; saturate outside it rather than overflow.
  lo = fminf(fmaxf(lo, -65504.f), 65504.f);
  hi = fminf(fmaxf(hi, -65504.f), 65504.f);
  const __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// SGLang's ue8m0_scale_from_amax (sgl_kernel/quantization/mxfp8.cuh).
SGL_DEVICE uint8_t ue8m0_from_amax(float amax, float& inv_scale) {
  const float normalized = amax * (1.0f / 448.0f);
  const uint32_t bits = __float_as_uint(normalized);
  const uint32_t exponent = (bits >> 23) & 0xFFu;
  const uint32_t mantissa = bits & 0x7FFFFFu;
  const bool bump = (mantissa != 0u) && !((exponent == 0u) && (mantissa <= 0x400000u));
  const uint32_t sf = (normalized <= 0.0f) ? 0u : min(exponent + static_cast<uint32_t>(bump), 254u);
  inv_scale = (sf == 0u) ? 0.0f : __uint_as_float((254u - sf) << 23);
  return static_cast<uint8_t>(sf);
}

SGL_DEVICE int64_t swizzle_128x4(int64_t row, int64_t group, int64_t n_col_blocks) {
  const int64_t tile = (row >> 7) * n_col_blocks + (group >> 2);
  return (tile << 9) + ((row & 31) << 4) + (((row & 127) >> 5) << 2) + (group & 3);
}

// S^T = K Q^T for one m16 key tile at `a_addr` (lane's ldmatrix row address).
template <int kHeadTiles>
SGL_DEVICE void qk_tile(float (&s_acc)[kHeadTiles][4], uint32_t a_addr, const __half* q_tile, int group, int tig) {
  float acc[kHeadTiles][2][4] = {};
#pragma unroll
  for (int kk = 0; kk < kQkSteps; ++kk) {
    uint32_t r[4];
    ldmatrix_x4(r, a_addr + kk * 32);
    const uint32_t a00 = e4m3x2_to_half2(r[0]);
    const uint32_t a01 = e4m3x2_to_half2(r[1]);
    const uint32_t a02 = e4m3x2_to_half2(r[0] >> 16);
    const uint32_t a03 = e4m3x2_to_half2(r[1] >> 16);
    const uint32_t a10 = e4m3x2_to_half2(r[2]);
    const uint32_t a11 = e4m3x2_to_half2(r[3]);
    const uint32_t a12 = e4m3x2_to_half2(r[2] >> 16);
    const uint32_t a13 = e4m3x2_to_half2(r[3] >> 16);
#pragma unroll
    for (int ht = 0; ht < kHeadTiles; ++ht) {
      const __half* q_frag = q_tile + (ht * 8 + group) * kQRowHalves + 4 * tig + kk * 32;
      const uint2 b0 = *reinterpret_cast<const uint2*>(q_frag);
      const uint2 b1 = *reinterpret_cast<const uint2*>(q_frag + 16);
      mma_f16(acc[ht][0], a00, a01, a02, a03, b0.x, b0.y);
      mma_f16(acc[ht][1], a10, a11, a12, a13, b1.x, b1.y);
    }
  }
#pragma unroll
  for (int ht = 0; ht < kHeadTiles; ++ht) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      s_acc[ht][i] = acc[ht][0][i] + acc[ht][1][i];
    }
  }
}

/**
 * One head's 16 v rows of the v_b product (as GLM-5.3's vb_rows): d[0] = row g, d[2] = row g + 8.
 */
SGL_DEVICE void vb_rows(float (&d)[4], uint32_t a_addr, const uint32_t* o_words, int tig) {
  float acc[4] = {};
#pragma unroll
  for (int j = 0; j < kVbKSteps; ++j) {
    uint32_t a[4];
    ldmatrix_x4(a, a_addr + j * 32);
    mma_bf16(acc, a[0], a[1], a[2], a[3], o_words[8 * j + tig], o_words[8 * j + tig + 4]);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    d[i] = acc[i];
  }
}

#endif  // defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)

/**
 * \brief Sparse MLA decode of one query row per 16-CTA cluster (GLM-5.4).
 *
 * Position j < 2048 of row r (prefix bank) is used iff j < min(seq_lens[r], 2048) and
 * 0 <= indices[r, j] < num_slots; with kDual, window position w < 128 is used iff
 * 0 <= idx_b[r, w] < num_slots_b. Both banks enter one softmax. Scores are FP32 sums of
 * FP16(q) x e4m3(K) products times `scale_log2` (base 2); P = exp2(S - CTA max) enters P.V in
 * FP16; partials merge in FP32.
 *
 * PDL as GLM-5.3's kernel: before `griddepcontrol.wait` only shared memory, the cluster
 * barrier and weights (v_b) are touched.
 */
template <int kHeads, bool kUsePDL, bool kFuseVb, bool kMxOut, bool kDual, bool kFlagWait = false>
__global__ void __launch_bounds__(kThreads, kHeads == 8 && !kFuseVb ? 2 : 1)
    glm54_back_attn_kernel(const __grid_constant__ Params params) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  static_assert(!kFuseVb || kHeads == 8, "the v_b fold maps warp h to head h");
  static_assert(!kMxOut || kFuseVb, "the MXFP8 epilogue is the fold's");
  using L = Layout<kHeads, kDual>;
  constexpr int kHeadTiles = L::kHeadTiles;
  constexpr int kPRowH = kPRow<kDual>;
  extern __shared__ __align__(128) uint8_t smem[];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group = lane >> 2;
  const int tig = lane & 3;
  const int split = blockIdx.x;
  const int row = static_cast<int>(blockIdx.y) / params.head_groups;
  const int h0 = (static_cast<int>(blockIdx.y) - row * params.head_groups) * kHeads;
  const int total_heads = params.head_groups * kHeads;
  uint64_t* const dbg =
      params.dbg != nullptr && tid == 0 ? params.dbg + (blockIdx.y * gridDim.x + blockIdx.x) * 4 : nullptr;
  if (dbg != nullptr) dbg[0] = globaltimer_ns();

  uint8_t* k_tile = smem + L::kKTile;
  __half* q_tile = reinterpret_cast<__half*>(smem + L::kQTile);
  __half* p_tile = reinterpret_cast<__half*>(smem + L::kPTile);
  float* recv = reinterpret_cast<float*>(smem + L::kRecv);
  float* recv_stats = reinterpret_cast<float*>(smem + L::kRecvStats);
  float* red_max = reinterpret_cast<float*>(smem + L::kRedMax);
  float* red_sum = reinterpret_cast<float*>(smem + L::kRedSum);
  const uint32_t gather_bar = smem_addr(smem + L::kBarriers + warp * 8);
  const uint32_t recv_bar = smem_addr(smem + L::kBarriers + kWarps * 8);
  [[maybe_unused]] uint32_t vb_bar = 0;
  [[maybe_unused]] uint32_t vb_late_bar = 0;
  [[maybe_unused]] uint32_t gathered_bar = 0;
  [[maybe_unused]] uint32_t amax_bar = 0;
  if constexpr (kFuseVb) {
    vb_bar = smem_addr(smem + FoldLayout<kHeads, kDual>::kBarriers);
    vb_late_bar = vb_bar + 8;
    gathered_bar = vb_bar + 16;
    amax_bar = vb_bar + 24;
  }
  // Lanes that gather a key row: 16 prefix keys per warp, plus warp 0's 8 window keys.
  const int gather_lanes = (kDual && warp == 0) ? kKeysPerWarp + kWindowPerCta : kKeysPerWarp;

  if (lane == 0) {
    mbar_init(gather_bar, gather_lanes);
    if (warp == 0) {
      mbar_init(recv_bar, 1);
      if constexpr (kFuseVb) {
        mbar_init(vb_bar, 1);
        mbar_init(vb_late_bar, 1);
        mbar_init(gathered_bar, 1);
        mbar_init(amax_bar, 1);
      }
    }
    fence_mbar_init();
    if (warp == 0) {
      mbar_arrive_expect_tx(recv_bar, L::kRecvBytes);
      if constexpr (kFuseVb) {
        mbar_arrive_expect_tx(gathered_bar, FoldLayout<kHeads, kDual>::kGatheredOBytes);
        mbar_arrive_expect_tx(vb_bar, FoldLayout<kHeads, kDual>::kEarlyVbBytes);
        mbar_arrive_expect_tx(vb_late_bar, FoldLayout<kHeads, kDual>::kLateVbBytes);
        if constexpr (kMxOut) {
          mbar_arrive_expect_tx(amax_bar, kHeads * 4);
        } else {
          mbar_arrive(amax_bar);
        }
      }
    }
  }
  __syncthreads();
  cluster_arrive_relaxed();

  if constexpr (kFuseVb) {
    using F = FoldLayout<kHeads, kDual>;
    if (tid < F::kEarlyCopies) {
      const int head = tid / kVPerCta;
      const int v = tid - head * kVPerCta;
      const __nv_bfloat16* src =
          params.vb_proj + (static_cast<int64_t>(h0 + head) * kVHeadDim + split * kVPerCta + v) * kHeadDimV;
      bulk_copy_g2s(smem_addr(smem + F::kVb + head * kVbSliceBytes + v * kVbRowBytes), src, kVbRowCopyBytes, vb_bar);
    }
  }

  if constexpr (kFlagWait) {
    // The front publishes q (absorb + q_pe) per head and the KV rows with release counts: acquiring them orders
    // every input after the front's own dependency wait, so griddepcontrol.wait is not needed.
    // Warp 0 polls all its words at once (lane h < kHeads: head h0 + h; lane kHeads: the KV rows): one L2 round
    // trip per poll, not one per word (serial acquires cost ~0.3 us each).
    static_assert(kHeads < 32, "one lane per word");
    if (warp == 0) {
      const uint32_t* word = lane < kHeads ? params.hand + h0 + lane : params.hand + kHandKv;
      const uint32_t target = lane < kHeads ? params.hand_head_target : params.hand_kv_target;
      bool ready = lane > kHeads;
      const uint64_t t0 = globaltimer_ns();
      while (!__all_sync(0xffffffffU, ready)) {
        if (!ready) {
          ready = ld_acquire_u32(word) >= target;
          if (!ready && globaltimer_ns() - t0 > 2000000000ull) __trap();
        }
      }
    }
    __syncthreads();
    // The KV rows are read by bulk copies (async proxy) after a generic-proxy acquire.
    asm volatile("fence.proxy.async.global;\n" ::: "memory");
  } else {
    device::PDLWaitPrimary<kUsePDL>();
  }
  if (dbg != nullptr) dbg[1] = globaltimer_ns();

  uint4 q_raw[L::kQChunksPerThread];
#pragma unroll
  for (int i = 0; i < L::kQChunksPerThread; ++i) {
    const int chunk = tid + i * kThreads;
    if (chunk < L::kQChunks) {
      const int head = chunk / (kHeadDimQk / 8);
      const int col = (chunk - head * (kHeadDimQk / 8)) * 8;
      const __nv_bfloat16* src = col < kHeadDimV
          ? params.q + row * params.q_row_stride + (h0 + head) * params.q_head_stride + col
          : params.q_rope + row * params.rope_row_stride + (h0 + head) * params.rope_head_stride + (col - kHeadDimV);
      q_raw[i] = ld_global_v4(src);
    }
  }

  bool valid = false;
  int32_t slot = 0;
  // Lane l < 16 of warp w: prefix position 128 s + 16 w + l, K row 16 w + l; warp 0 lane
  // 16 + i (kDual): window position 8 s + i, K row 128 + i.
  const bool window_lane = kDual && warp == 0 && lane >= kKeysPerWarp && lane < kKeysPerWarp + kWindowPerCta;
  const int k_row = window_lane ? kKeysPerCta + (lane - kKeysPerWarp) : warp * kKeysPerWarp + lane;
  uint8_t* my_row = k_tile + k_row * kKRowBytes;
  if (lane < kKeysPerWarp) {
    const int key = split * kKeysPerCta + warp * kKeysPerWarp + lane;
    slot = ld_global_s32(params.indices + static_cast<int64_t>(row) * params.indices_stride + key);
    const int32_t seq_len = ld_global_s32(params.seq_lens + row);
    valid = key < seq_len && slot >= 0 && static_cast<int64_t>(slot) < params.num_slots;
  } else if (window_lane) {
    const int key = split * kWindowPerCta + (lane - kKeysPerWarp);
    slot = ld_global_s32(params.idx_b + static_cast<int64_t>(row) * params.idx_b_stride + key);
    valid = slot >= 0 && static_cast<int64_t>(slot) < params.num_slots_b;
  }
  if (valid) {
    mbar_arrive_expect_tx(gather_bar, kHeadDimQk);
    const uint8_t* base = window_lane ? params.kv_b : params.kv;
    bulk_copy_g2s(smem_addr(my_row), base + static_cast<int64_t>(slot) * kHeadDimQk, kHeadDimQk, gather_bar);
  }
  const uint32_t valid_bits = __ballot_sync(0xffffffffU, valid);

#pragma unroll
  for (int i = 0; i < L::kQChunksPerThread; ++i) {
    const int chunk = tid + i * kThreads;
    if (chunk < L::kQChunks) {
      const int head = chunk / (kHeadDimQk / 8);
      const int col = (chunk - head * (kHeadDimQk / 8)) * 8;
      uint4 h;
      h.x = bf16x2_to_half2(q_raw[i].x);
      h.y = bf16x2_to_half2(q_raw[i].y);
      h.z = bf16x2_to_half2(q_raw[i].z);
      h.w = bf16x2_to_half2(q_raw[i].w);
      *reinterpret_cast<uint4*>(q_tile + head * kQRowHalves + col) = h;
    }
  }

  device::PDLTriggerSecondary<kUsePDL>();

  const bool cta_active = __syncthreads_or(valid ? 1 : 0) != 0;

  if (cta_active && lane < gather_lanes && !valid) {
#pragma unroll 4
    for (int c = 0; c < kHeadDimQk / 16; ++c) {
      *reinterpret_cast<uint4*>(my_row + c * 16) = make_uint4(0U, 0U, 0U, 0U);
    }
    mbar_arrive(gather_bar);
  }
  if constexpr (kDual) {
    // K rows 136..143 (the window tile's dead half) are always zero.
    if (cta_active && warp == 0 && lane >= kKeysPerWarp + kWindowPerCta) {
      uint8_t* dead = k_tile + (kKeysPerCta + lane - kKeysPerWarp) * kKRowBytes;
#pragma unroll 4
      for (int c = 0; c < kHeadDimQk / 16; ++c) {
        *reinterpret_cast<uint4*>(dead + c * 16) = make_uint4(0U, 0U, 0U, 0U);
      }
    }
  }

  if (cta_active) {
    mbar_wait(gather_bar, 0);
    __syncwarp();

    float s_acc[kHeadTiles][4];
    qk_tile<kHeadTiles>(
        s_acc,
        smem_addr(k_tile + (warp * kKeysPerWarp + (lane & 15)) * kKRowBytes + (lane >> 4) * 16),
        q_tile,
        group,
        tig);
    [[maybe_unused]] float s_win[kHeadTiles][4];
    const bool has_win = kDual && warp == 0;
    if constexpr (kDual) {
      if (has_win) {
        qk_tile<kHeadTiles>(
            s_win, smem_addr(k_tile + (kKeysPerCta + (lane & 15)) * kKRowBytes + (lane >> 4) * 16), q_tile, group, tig);
      }
    }

    const bool valid0 = (valid_bits >> group) & 1U;
    const bool valid1 = (valid_bits >> (group + 8)) & 1U;
    // Window tile rows: group -> window key group (lane 16 + group), group + 8 -> dead.
    const bool win_valid0 = group < kWindowPerCta && ((valid_bits >> (kKeysPerWarp + group)) & 1U);
    float s[kHeadTiles][4];
    [[maybe_unused]] float sw[kHeadTiles][4];
#pragma unroll
    for (int ht = 0; ht < kHeadTiles; ++ht) {
      s[ht][0] = valid0 ? s_acc[ht][0] * params.scale_log2 : -INFINITY;
      s[ht][1] = valid0 ? s_acc[ht][1] * params.scale_log2 : -INFINITY;
      s[ht][2] = valid1 ? s_acc[ht][2] * params.scale_log2 : -INFINITY;
      s[ht][3] = valid1 ? s_acc[ht][3] * params.scale_log2 : -INFINITY;
      float max_a = fmaxf(s[ht][0], s[ht][2]);
      float max_b = fmaxf(s[ht][1], s[ht][3]);
      if constexpr (kDual) {
        if (has_win) {
          sw[ht][0] = win_valid0 ? s_win[ht][0] * params.scale_log2 : -INFINITY;
          sw[ht][1] = win_valid0 ? s_win[ht][1] * params.scale_log2 : -INFINITY;
          sw[ht][2] = -INFINITY;
          sw[ht][3] = -INFINITY;
          max_a = fmaxf(max_a, sw[ht][0]);
          max_b = fmaxf(max_b, sw[ht][1]);
        }
      }
#pragma unroll
      for (int offset = 4; offset < 32; offset <<= 1) {
        max_a = fmaxf(max_a, __shfl_xor_sync(0xffffffffU, max_a, offset));
        max_b = fmaxf(max_b, __shfl_xor_sync(0xffffffffU, max_b, offset));
      }
      if (lane < 4) {
        red_max[warp * kHeads + ht * 8 + 2 * tig] = max_a;
        red_max[warp * kHeads + ht * 8 + 2 * tig + 1] = max_b;
      }
    }
    __syncthreads();

#pragma unroll
    for (int ht = 0; ht < kHeadTiles; ++ht) {
      float head_max_a = -INFINITY;
      float head_max_b = -INFINITY;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        head_max_a = fmaxf(head_max_a, red_max[w * kHeads + ht * 8 + 2 * tig]);
        head_max_b = fmaxf(head_max_b, red_max[w * kHeads + ht * 8 + 2 * tig + 1]);
      }
      float p[4];
      p[0] = s[ht][0] == -INFINITY ? 0.f : fast_exp2(s[ht][0] - head_max_a);
      p[1] = s[ht][1] == -INFINITY ? 0.f : fast_exp2(s[ht][1] - head_max_b);
      p[2] = s[ht][2] == -INFINITY ? 0.f : fast_exp2(s[ht][2] - head_max_a);
      p[3] = s[ht][3] == -INFINITY ? 0.f : fast_exp2(s[ht][3] - head_max_b);

      float sum_a = p[0] + p[2];
      float sum_b = p[1] + p[3];
      [[maybe_unused]] float pw[2] = {0.f, 0.f};
      if constexpr (kDual) {
        if (has_win) {
          pw[0] = sw[ht][0] == -INFINITY ? 0.f : fast_exp2(sw[ht][0] - head_max_a);
          pw[1] = sw[ht][1] == -INFINITY ? 0.f : fast_exp2(sw[ht][1] - head_max_b);
          sum_a += pw[0];
          sum_b += pw[1];
        }
      }
#pragma unroll
      for (int offset = 4; offset < 32; offset <<= 1) {
        sum_a += __shfl_xor_sync(0xffffffffU, sum_a, offset);
        sum_b += __shfl_xor_sync(0xffffffffU, sum_b, offset);
      }
      if (lane < 4) {
        red_sum[warp * kHeads + ht * 8 + 2 * tig] = sum_a;
        red_sum[warp * kHeads + ht * 8 + 2 * tig + 1] = sum_b;
      }
      const int key = warp * kKeysPerWarp + group;
      const int head = ht * 8 + 2 * tig;
      p_tile[head * kPRowH + key] = __float2half_rn(p[0]);
      p_tile[(head + 1) * kPRowH + key] = __float2half_rn(p[1]);
      p_tile[head * kPRowH + key + 8] = __float2half_rn(p[2]);
      p_tile[(head + 1) * kPRowH + key + 8] = __float2half_rn(p[3]);
      if constexpr (kDual) {
        if (has_win) {
          const int wkey = kKeysPerCta + group;
          p_tile[head * kPRowH + wkey] = __float2half_rn(pw[0]);
          p_tile[(head + 1) * kPRowH + wkey] = __float2half_rn(pw[1]);
          p_tile[head * kPRowH + wkey + 8] = __float2half_rn(0.f);
          p_tile[(head + 1) * kPRowH + wkey + 8] = __float2half_rn(0.f);
        }
      }
    }
    __syncthreads();
  }

  cluster_wait();

#pragma unroll
  for (int i = 0; i < L::kStatsPerThread; ++i) {
    const int item = tid + i * kThreads;
    const int index = item / kSplits;
    const int dest = item % kSplits;
    const int head = index % kHeads;
    const bool is_max = index < kHeads;
    float value = is_max ? -INFINITY : 0.f;
    if (cta_active) {
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        value = is_max ? fmaxf(value, red_max[w * kHeads + head]) : value + red_sum[w * kHeads + head];
      }
    }
    store_async(map_to_rank(smem_addr(recv_stats + index * kSplits + split), dest), value, map_to_rank(recv_bar, dest));
  }

  {
    const uint32_t recv_base = smem_addr(recv);
    if (cta_active) {
      uint32_t p_frag[kHeadTiles][kPvSteps][2][2];
      [[maybe_unused]] uint32_t pw_frag[kHeadTiles][2];
#pragma unroll
      for (int ht = 0; ht < kHeadTiles; ++ht) {
        const __half* p_row = p_tile + (ht * 8 + group) * kPRowH + 2 * tig;
#pragma unroll
        for (int ks = 0; ks < kPvSteps; ++ks) {
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            p_frag[ht][ks][half][0] = *reinterpret_cast<const uint32_t*>(p_row + ks * 32 + half * 16);
            p_frag[ht][ks][half][1] = *reinterpret_cast<const uint32_t*>(p_row + ks * 32 + half * 16 + 8);
          }
        }
        if constexpr (kDual) {
          pw_frag[ht][0] = *reinterpret_cast<const uint32_t*>(p_row + kKeysPerCta);
          pw_frag[ht][1] = *reinterpret_cast<const uint32_t*>(p_row + kKeysPerCta + 8);
        }
      }
      const uint32_t v_addr = smem_addr(k_tile + lane * kKRowBytes + warp * kDimsPerWarp);
      [[maybe_unused]] const uint32_t vw_addr =
          smem_addr(k_tile + (kKeysPerCta + (lane & 15)) * kKRowBytes + warp * kDimsPerWarp);
#pragma unroll
      for (int mt = 0; mt < kPvTilesPerWarp; ++mt) {
        float part[kHeadTiles][kPvSteps][2][4] = {};
        [[maybe_unused]] float partw[kHeadTiles][4] = {};
#pragma unroll
        for (int ks = 0; ks < kPvSteps; ++ks) {
          uint32_t r[4];
          ldmatrix_x4_trans(r, v_addr + ks * 32 * kKRowBytes + mt * 16);
          uint32_t dim_even[4];
          uint32_t dim_odd[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const uint32_t pairs = __byte_perm(r[j], 0, 0x3120);
            dim_even[j] = e4m3x2_to_half2(pairs);
            dim_odd[j] = e4m3x2_to_half2(pairs >> 16);
          }
#pragma unroll
          for (int ht = 0; ht < kHeadTiles; ++ht) {
            mma_f16(
                part[ht][ks][0],
                dim_even[0],
                dim_odd[0],
                dim_even[1],
                dim_odd[1],
                p_frag[ht][ks][0][0],
                p_frag[ht][ks][0][1]);
            mma_f16(
                part[ht][ks][1],
                dim_even[2],
                dim_odd[2],
                dim_even[3],
                dim_odd[3],
                p_frag[ht][ks][1][0],
                p_frag[ht][ks][1][1]);
          }
        }
        if constexpr (kDual) {
          uint32_t r[2];
          ldmatrix_x2_trans(r, vw_addr + mt * 16);
          uint32_t dim_even[2];
          uint32_t dim_odd[2];
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const uint32_t pairs = __byte_perm(r[j], 0, 0x3120);
            dim_even[j] = e4m3x2_to_half2(pairs);
            dim_odd[j] = e4m3x2_to_half2(pairs >> 16);
          }
#pragma unroll
          for (int ht = 0; ht < kHeadTiles; ++ht) {
            mma_f16(partw[ht], dim_even[0], dim_odd[0], dim_even[1], dim_odd[1], pw_frag[ht][0], pw_frag[ht][1]);
          }
        }
        const int dim = warp * kDimsPerWarp + mt * 16 + 2 * group;
        const uint32_t dest = dim / kDimsPerCta;
        const int local_dim = dim - static_cast<int>(dest) * kDimsPerCta;
        const uint32_t remote_bar = map_to_rank(recv_bar, dest);
#pragma unroll
        for (int ht = 0; ht < kHeadTiles; ++ht) {
          float o[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            o[i] = ((part[ht][0][0][i] + part[ht][0][1][i]) + (part[ht][1][0][i] + part[ht][1][1][i])) +
                   ((part[ht][2][0][i] + part[ht][2][1][i]) + (part[ht][3][0][i] + part[ht][3][1][i]));
            if constexpr (kDual) {
              o[i] += partw[ht][i];
            }
          }
          const uint32_t addr_a =
              recv_base + ((split * kHeads + ht * 8 + 2 * tig) * kDimsPerCta + local_dim) * sizeof(float);
          const uint32_t addr_b = addr_a + kDimsPerCta * sizeof(float);
          store_async2(map_to_rank(addr_a, dest), o[0], o[2], remote_bar);
          store_async2(map_to_rank(addr_b, dest), o[1], o[3], remote_bar);
        }
      }
    } else {
#pragma unroll
      for (int mt = 0; mt < kPvTilesPerWarp; ++mt) {
        const int dim = warp * kDimsPerWarp + mt * 16 + 2 * group;
        const uint32_t dest = dim / kDimsPerCta;
        const int local_dim = dim - static_cast<int>(dest) * kDimsPerCta;
        const uint32_t remote_bar = map_to_rank(recv_bar, dest);
#pragma unroll
        for (int ht = 0; ht < kHeadTiles; ++ht) {
          const uint32_t addr_a =
              recv_base + ((split * kHeads + ht * 8 + 2 * tig) * kDimsPerCta + local_dim) * sizeof(float);
          const uint32_t addr_b = addr_a + kDimsPerCta * sizeof(float);
          store_async2(map_to_rank(addr_a, dest), 0.f, 0.f, remote_bar);
          store_async2(map_to_rank(addr_b, dest), 0.f, 0.f, remote_bar);
        }
      }
    }
  }

  if constexpr (kFuseVb) {
    using F = FoldLayout<kHeads, kDual>;
    __syncthreads();
    if (warp == 0 && lane < kVPerCta) {
      fence_proxy_async_smem();
      const __nv_bfloat16* src =
          params.vb_proj + (static_cast<int64_t>(h0 + kHeads - 1) * kVHeadDim + split * kVPerCta + lane) * kHeadDimV;
      bulk_copy_g2s(smem_addr(smem + F::kVbLate + lane * kVbRowBytes), src, kVbRowCopyBytes, vb_late_bar);
    }
  }

  mbar_wait_cluster(recv_bar, 0);

#pragma unroll
  for (int hh = 0; hh < L::kMergeHeadsPerWarp; ++hh) {
    const int head = warp + hh * kWarps;
    const float peer_max = lane < kSplits ? recv_stats[head * kSplits + lane] : -INFINITY;
    const float peer_sum = lane < kSplits ? recv_stats[(kHeads + head) * kSplits + lane] : 0.f;
    float global_max = peer_max;
#pragma unroll
    for (int offset = kSplits / 2; offset > 0; offset >>= 1) {
      global_max = fmaxf(global_max, __shfl_xor_sync(0xffffffffU, global_max, offset));
    }
    const float weight = peer_max == -INFINITY ? 0.f : fast_exp2(peer_max - global_max);
    float sum = weight * peer_sum;
#pragma unroll
    for (int offset = kSplits / 2; offset > 0; offset >>= 1) {
      sum += __shfl_xor_sync(0xffffffffU, sum, offset);
    }
    sum = __shfl_sync(0xffffffffU, sum, 0);
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < kSplits; ++i) {
      acc += __shfl_sync(0xffffffffU, weight, i) * recv[(i * kHeads + head) * kDimsPerCta + lane];
    }
    const float result = sum > 0.f ? acc * (params.out_scale / sum) : 0.f;
    if constexpr (!kFuseVb) {
      params.out[(static_cast<int64_t>(row) * total_heads + h0 + head) * kHeadDimV + split * kDimsPerCta + lane] =
          __float2bfloat16_rn(result);
    } else {
      const uint32_t mine = __bfloat16_as_ushort(__float2bfloat16_rn(result));
      const int chunk = lane & 3;
      uint32_t words[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t lo = __shfl_sync(0xffffffffU, mine, 8 * chunk + 2 * i);
        const uint32_t hi = __shfl_sync(0xffffffffU, mine, 8 * chunk + 2 * i + 1);
        words[i] = (lo & 0xffffU) | (hi << 16);
      }
      const uint32_t local = smem_addr(
          smem + FoldLayout<kHeads, kDual>::kGatheredO + (head * kHeadDimV + split * kDimsPerCta + 8 * chunk) * 2);
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const uint32_t dest = static_cast<uint32_t>((lane >> 2) + 8 * k);
        store_async_v4(map_to_rank(local, dest), words, map_to_rank(gathered_bar, dest));
      }
    }
  }

  if constexpr (kFuseVb) {
    using F = FoldLayout<kHeads, kDual>;
    mbar_wait_cluster(gathered_bar, 0);
    const int head = warp;
    if (head < F::kEarlyHeads) {
      mbar_wait(vb_bar, 0);
    } else {
      mbar_wait(vb_late_bar, 0);
    }
    const uint8_t* w_head = head < F::kEarlyHeads ? smem + F::kVb + head * kVbSliceBytes : smem + F::kVbLate;
    const uint32_t a_addr = smem_addr(w_head + (lane & 15) * kVbRowBytes + (lane >> 4) * 16);
    const uint32_t* o_words = reinterpret_cast<const uint32_t*>(smem + F::kGatheredO + head * kHeadDimV * 2);
    float d[4];
    vb_rows(d, a_addr, o_words, tig);
    if constexpr (kMxOut) {
      // 32-wide groups pair CTAs 2k and 2k + 1: exchange this CTA's 16-value amax of the head.
      float* amax_peer = reinterpret_cast<float*>(smem + F::kAmax);
      float a = fmaxf(fabsf(d[0]), fabsf(d[2]));
      a = fmaxf(a, __shfl_xor_sync(0xffffffffU, a, 4));
      a = fmaxf(a, __shfl_xor_sync(0xffffffffU, a, 8));
      a = fmaxf(a, __shfl_xor_sync(0xffffffffU, a, 16));
      if (lane == 0) {
        const uint32_t partner = static_cast<uint32_t>(split ^ 1);
        store_async(map_to_rank(smem_addr(amax_peer + head), partner), a, map_to_rank(amax_bar, partner));
      }
      mbar_wait_cluster(amax_bar, 0);
      float inv_scale = 0.f;
      const uint8_t sf = ue8m0_from_amax(fmaxf(a, amax_peer[head]), inv_scale);
      if (tig == 0) {
        uint8_t* dst = params.q_out + static_cast<int64_t>(row) * params.q_out_stride + (h0 + head) * kVHeadDim +
                       split * kVPerCta + group;
        dst[0] = __nv_cvt_float_to_fp8(d[0] * inv_scale, __NV_SATFINITE, __NV_E4M3);
        dst[8] = __nv_cvt_float_to_fp8(d[2] * inv_scale, __NV_SATFINITE, __NV_E4M3);
      }
      if (lane == 0 && (split & 1) == 0) {
        params.sf_out[swizzle_128x4(row, ((h0 + head) * kVHeadDim + split * kVPerCta) / 32, params.sf_col_blocks)] = sf;
      }
      if (params.out != nullptr && tig == 0) {
        __nv_bfloat16* dst = params.out + static_cast<int64_t>(row) * params.out_stride + (h0 + head) * kVHeadDim +
                             split * kVPerCta + group;
        dst[0] = __float2bfloat16_rn(d[0]);
        dst[8] = __float2bfloat16_rn(d[2]);
      }
    } else {
      if (tig == 0) {
        __nv_bfloat16* dst = params.out + static_cast<int64_t>(row) * params.out_stride + (h0 + head) * kVHeadDim +
                             split * kVPerCta + group;
        dst[0] = __float2bfloat16_rn(d[0]);
        dst[8] = __float2bfloat16_rn(d[2]);
      }
    }
  }
  if (dbg != nullptr) dbg[2] = globaltimer_ns();
  if constexpr (kFlagWait) {
    // Arrival count off the critical path: every CTA is past its poll here; the last one zeroes the words for the
    // next launch (the next producer increments them only after this grid completes).
    if (tid == 0) {
      const uint32_t total = gridDim.x * gridDim.y;
      if (atom_add_acq_rel_u32(params.hand + kHandDone, 1u) == total - 1) {
        for (int i = 0; i <= kHandDone; ++i) {
          st_relaxed_u32(params.hand + i, 0u);
        }
      }
    }
    // Keep stream order transitive: this grid completes only after the front has (its counter reset and tail),
    // so the next kernels' dependency waits cover both. Returns at once when the front is long done.
    device::PDLWaitPrimary<kUsePDL>();
  }
  if (dbg != nullptr) dbg[3] = globaltimer_ns();
#else
  __trap();
#endif
}

}  // namespace glm54_back_attn

/**
 * \brief Host launcher: one 16-CTA cluster per (row, group of kHeads heads); HT = the tensors' head count, a
 * multiple of kHeads (8 / 16 / 64 at TP8 / TP4 / attention-TP1), rows x HT / kHeads <= 65535.
 *
 * run(out, q, kv, indices, seq_lens, kv_b, idx_b, vb_proj, q_out, sf_out, scale_log2, out_scale, smem):
 * - out: [rows, HT, 512] bf16 (plain) or [rows, >= HT * 256] bf16 (fold); with kMxOut an
 *   empty (0-element) tensor skips the bf16 copy.
 * - q: [rows, HT, >= 512] bf16 (absorbed nope; unit inner stride, 16 B aligned rows/heads);
 *   q_rope: [rows, HT, 64] bf16 likewise (pass q itself when q holds 576 dims).
 * - kv / kv_b: [slots, 576] e4m3 rows; indices [rows, >= 2048], idx_b [rows, >= 128] int32.
 * - vb_proj: [HT, 256, 512] bf16 (fold); q_out [rows, >= HT * 256] e4m3 and sf_out the
 *   swizzled scales (>= 128 x 4 x ceil(cols / 128) bytes per 128 rows, rows >= `rows` kept zero
 *   by the caller) for kMxOut. Unused tensors are not read.
 */
template <int kHeads, bool kUsePDL, bool kFuseVb, bool kMxOut, bool kDual, bool kFlagWait = false>
struct Glm54BackAttn {
  using Layout = glm54_back_attn::Layout<kHeads, kDual>;
  static constexpr auto kKernel =
      glm54_back_attn::glm54_back_attn_kernel<kHeads, kUsePDL, kFuseVb, kMxOut, kDual, kFlagWait>;
  static constexpr int64_t kSmemBytes = [] {
    if constexpr (kFuseVb) {
      return static_cast<int64_t>(glm54_back_attn::FoldLayout<kHeads, kDual>::kBytes);
    } else {
      return static_cast<int64_t>(Layout::kBytes);
    }
  }();

  static int64_t smem_bytes() {
    return kSmemBytes;
  }

  static void ensure_smem_limit(int device_id, int64_t bytes) {
    static std::mutex mutex;
    static std::map<int, int64_t> configured;
    const std::lock_guard<std::mutex> lock(mutex);
    int64_t& limit = configured[device_id];
    if (bytes <= limit) return;
    tvm::ffi::CUDADeviceGuard guard(device_id);
    CHECK_CUDA(cudaFuncSetAttribute(kKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
    CHECK_CUDA(cudaFuncSetAttribute(kKernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    limit = bytes;
  }

  static void
  run(tvm::ffi::TensorView out,
      tvm::ffi::TensorView q,
      tvm::ffi::TensorView q_rope,
      tvm::ffi::TensorView kv,
      tvm::ffi::TensorView indices,
      tvm::ffi::TensorView seq_lens,
      tvm::ffi::TensorView kv_b,
      tvm::ffi::TensorView idx_b,
      tvm::ffi::TensorView vb_proj,
      tvm::ffi::TensorView q_out,
      tvm::ffi::TensorView sf_out,
      tvm::ffi::TensorView hand,
      int64_t hand_head_target,
      int64_t hand_kv_target,
      tvm::ffi::TensorView dbg,
      double scale_log2,
      double out_scale,
      int64_t smem) {
    using namespace host;
    namespace fd = glm_ll_sparse_mla_fd;
    namespace ba = glm54_back_attn;
    auto R = SymbolicSize{"rows"};
    auto S = SymbolicSize{"num_slots"};
    auto W = SymbolicSize{"indices_width"};
    auto IS = SymbolicSize{"indices_row_stride"};
    auto B = SymbolicSize{"seq_lens_len"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    auto QD = SymbolicSize{"q_dim"};
    auto QR = SymbolicSize{"q_row_stride"};
    auto QH = SymbolicSize{"q_head_stride"};
    auto PD = SymbolicSize{"rope_dim"};
    auto PR = SymbolicSize{"rope_row_stride"};
    auto PH = SymbolicSize{"rope_head_stride"};
    auto HT = SymbolicSize{"heads"};
    TensorMatcher({R, HT, QD})  //
        .with_strides({QR, QH, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(q);
    TensorMatcher({R, HT, PD})  //
        .with_strides({PR, PH, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(q_rope);
    CHECK_HOST(QD.unwrap() >= fd::kHeadDimV) << "q holds " << QD.unwrap() << " dims";
    const int64_t heads = HT.unwrap();
    CHECK_HOST(heads % kHeads == 0 && heads > 0) << "heads " << heads << " not a multiple of " << kHeads;
    const bool rope_in_q = q_rope.data_ptr() == q.data_ptr();
    CHECK_HOST(rope_in_q ? QD.unwrap() >= fd::kHeadDimQk : PD.unwrap() >= fd::kHeadDimQk - fd::kHeadDimV)
        << "rope dims missing";
    CHECK_HOST(QR.unwrap() % 8 == 0 && QH.unwrap() % 8 == 0 && PR.unwrap() % 8 == 0 && PH.unwrap() % 8 == 0)
        << "q / q_rope strides must be multiples of 8 elements";
    TensorMatcher({S, fd::kHeadDimQk})  //
        .with_dtype<fp8_e4m3_t, uint8_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(kv);
    TensorMatcher({R, W})  //
        .with_strides({IS, 1})
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(indices);
    TensorMatcher({B})  //
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(seq_lens);
    const int64_t rows = R.unwrap();
    CHECK_HOST(W.unwrap() >= fd::kTopK) << "indices width " << W.unwrap() << " < " << fd::kTopK;
    CHECK_HOST(B.unwrap() >= rows) << "seq_lens holds " << B.unwrap() << " rows, need " << rows;
    CHECK_HOST(rows * (heads / kHeads) <= 65535) << "rows x head groups exceed gridDim.y";
    CHECK_HOST(smem >= kSmemBytes) << "smem " << smem << " below the kernel's " << kSmemBytes;

    ba::Params params = {};
    params.q = static_cast<const __nv_bfloat16*>(q.data_ptr());
    params.head_groups = static_cast<int>(heads / kHeads);
    params.q_row_stride = QR.unwrap();
    params.q_head_stride = QH.unwrap();
    if (rope_in_q) {
      params.q_rope = params.q + fd::kHeadDimV;
      params.rope_row_stride = QR.unwrap();
      params.rope_head_stride = QH.unwrap();
    } else {
      params.q_rope = static_cast<const __nv_bfloat16*>(q_rope.data_ptr());
      params.rope_row_stride = PR.unwrap();
      params.rope_head_stride = PH.unwrap();
    }
    params.kv = static_cast<const uint8_t*>(kv.data_ptr());
    params.indices = static_cast<const int32_t*>(indices.data_ptr());
    params.seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr());
    params.indices_stride = IS.unwrap();
    params.num_slots = S.unwrap();
    params.scale_log2 = static_cast<float>(scale_log2);
    params.out_scale = static_cast<float>(out_scale);
    if constexpr (kDual) {
      auto SB = SymbolicSize{"num_slots_b"};
      auto WB = SymbolicSize{"idx_b_width"};
      auto ISB = SymbolicSize{"idx_b_row_stride"};
      TensorMatcher({SB, fd::kHeadDimQk})  //
          .with_dtype<fp8_e4m3_t, uint8_t>()
          .with_device(device)
          .ensure_alignment(16)
          .verify(kv_b);
      TensorMatcher({R, WB})  //
          .with_strides({ISB, 1})
          .with_dtype<int32_t>()
          .with_device(device)
          .verify(idx_b);
      CHECK_HOST(WB.unwrap() >= ba::kWindow) << "idx_b width " << WB.unwrap() << " < " << ba::kWindow;
      params.kv_b = static_cast<const uint8_t*>(kv_b.data_ptr());
      params.idx_b = static_cast<const int32_t*>(idx_b.data_ptr());
      params.idx_b_stride = ISB.unwrap();
      params.num_slots_b = SB.unwrap();
    }
    if constexpr (kFuseVb) {
      static_assert(kHeads == 8, "the v_b fold clusters hold 8 heads");
      TensorMatcher({HT, ba::kVHeadDim, fd::kHeadDimV})  //
          .with_strides({ba::kVHeadDim * fd::kHeadDimV, fd::kHeadDimV, 1})
          .with_dtype<bf16_t>()
          .with_device(device)
          .verify(vb_proj);
      CHECK_HOST(reinterpret_cast<uintptr_t>(vb_proj.data_ptr()) % 16 == 0) << "vb_proj must be 16 B aligned";
      params.vb_proj = static_cast<const __nv_bfloat16*>(vb_proj.data_ptr());
      const bool want_bf16 = !kMxOut || out.numel() > 0;
      if (want_bf16) {
        auto OS = SymbolicSize{"out_row_stride"};
        auto OW = SymbolicSize{"out_width"};
        TensorMatcher({R, OW})  //
            .with_strides({OS, 1})
            .with_dtype<bf16_t>()
            .with_device(device)
            .verify(out);
        CHECK_HOST(OW.unwrap() >= heads * ba::kVHeadDim) << "out width " << OW.unwrap();
        params.out = static_cast<__nv_bfloat16*>(out.data_ptr());
        params.out_stride = OS.unwrap();
      }
      if constexpr (kMxOut) {
        auto QS = SymbolicSize{"q_out_row_stride"};
        auto QW = SymbolicSize{"q_out_width"};
        TensorMatcher({R, QW})  //
            .with_strides({QS, 1})
            .with_dtype<fp8_e4m3_t, uint8_t>()
            .with_device(device)
            .verify(q_out);
        CHECK_HOST(QW.unwrap() >= heads * ba::kVHeadDim) << "q_out width " << QW.unwrap();
        const int64_t cols = heads * ba::kVHeadDim;
        const int64_t col_blocks = (cols / 32 + 3) / 4;
        CHECK_HOST(sf_out.numel() >= ((rows + 127) / 128) * 512 * col_blocks) << "sf_out too small";
        params.q_out = static_cast<uint8_t*>(q_out.data_ptr());
        params.q_out_stride = QS.unwrap();
        params.sf_out = static_cast<uint8_t*>(sf_out.data_ptr());
        params.sf_col_blocks = col_blocks;
      }
    } else {
      TensorMatcher({R, HT, fd::kHeadDimV})  //
          .with_dtype<bf16_t>()
          .with_device(device)
          .verify(out);
      params.out = static_cast<__nv_bfloat16*>(out.data_ptr());
    }
    if constexpr (kFlagWait) {
      CHECK_HOST(heads <= ba::kHandHeads) << "hand counters cover " << ba::kHandHeads << " heads";
      params.hand = static_cast<uint32_t*>(hand.data_ptr());
      params.hand_head_target = static_cast<uint32_t>(hand_head_target);
      params.hand_kv_target = static_cast<uint32_t>(hand_kv_target);
    }
    params.dbg = dbg.data_ptr() == hand.data_ptr() ? nullptr : static_cast<uint64_t*>(dbg.data_ptr());
    if (rows == 0) return;
    ensure_smem_limit(device.unwrap().device_id, smem);
    LaunchKernel(
        dim3(fd::kSplits, static_cast<uint32_t>(rows * params.head_groups), 1),
        dim3(fd::kThreads, 1, 1),
        device.unwrap(),
        static_cast<std::size_t>(smem))
        .config({.use_pdl = kUsePDL, .cluster_dim = dim3(fd::kSplits, 1, 1)})(kKernel, params);
  }
};

}  // namespace sglang

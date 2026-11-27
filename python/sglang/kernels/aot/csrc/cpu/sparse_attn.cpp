#include <ATen/native/CPUBlas.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include "common.h"
#include "kv_quant.h"
#include "vec.h"

namespace {

using namespace sglang_cpu;

constexpr int64_t kBlockN = 32;   // KV tokens per AMX tile (2 x 16)
constexpr int64_t kHeadTile = 16; // Query heads per AMX tile

struct SlotRef {
  int64_t slot;
  uint8_t is_extra;
};

#if defined(CPU_CAPABILITY_AVX512) && defined(__AVX512BF16__)

// Dequantize one 32-element BF16 chunk (d0 = kb * 32) from a BF16, MXFP8, or V41_FP4 cache row.
inline __m512i load_kv_chunk32_bf16(
    const uint8_t* __restrict__ cache_base,
    int64_t page_bytes,
    int64_t page_size,
    const PagedKVAddr* addr,  // nullptr => contiguous BF16 [rows, D]
    int64_t slot,
    int64_t kb,
    int64_t D) {
  if (addr == nullptr) {
    const auto* bf_base = reinterpret_cast<const at::BFloat16*>(cache_base);
    return _mm512_loadu_si512(reinterpret_cast<const void*>(bf_base + slot * D + kb * 32));
  }
  const int64_t page = slot / page_size;
  const int64_t off = slot % page_size;
  const uint8_t* page_ptr = cache_base + page * page_bytes;
  const uint8_t* data_row = page_ptr + off * addr->data_stride;
  const uint8_t* scale_row = page_ptr + addr->scale_base + off * addr->scale_stride;
  if (addr->is_fp4) {
    return dequant_v41_fp4_32_to_bf16_avx512(data_row + kb * 16, scale_row[2 * kb], scale_row[2 * kb + 1]);
  }
  return dequant_mxfp8_32_to_bf16_avx512(data_row + kb * 32, scale_row[kb]);
}

inline void prefetch_kv_row(
    const uint8_t* __restrict__ cache_base,
    int64_t page_bytes,
    int64_t page_size,
    const PagedKVAddr* addr,
    int64_t slot,
    int64_t D) {
  if (addr == nullptr) {
    const char* p = reinterpret_cast<const char*>(cache_base) + slot * D * 2;
    for (int64_t off = 0; off < D * 2; off += 64) _mm_prefetch(p + off, _MM_HINT_T0);
    return;
  }
  const int64_t page = slot / page_size;
  const int64_t off = slot % page_size;
  const char* page_ptr = reinterpret_cast<const char*>(cache_base + page * page_bytes);
  const char* data_row = page_ptr + off * addr->data_stride;
  const int64_t total_bytes = addr->is_interleaved ? (addr->data_bytes + addr->scale_bytes) : addr->data_bytes;
  for (int64_t b = 0; b < total_bytes; b += 64) _mm_prefetch(data_row + b, _MM_HINT_T0);
  if (!addr->is_interleaved) {
    _mm_prefetch(page_ptr + addr->scale_base + off * addr->scale_stride, _MM_HINT_T0);
  }
}

// Load up to 32 KV tokens (bn <= 32, D multiple of 32), dequantize in registers, and pack BOTH:
//   K_vnni: [D / 2, kBlockN, 2] BF16 (for Q @ K^T brgemm with ldb = kBlockN)
//   V_vnni: [kBlockN / 2, D, 2] BF16 (for P @ V   brgemm with ldb = D)
inline void pack_kv_tile_amx(
    at::BFloat16* __restrict__ K_vnni,
    at::BFloat16* __restrict__ V_vnni,
    const SlotRef* __restrict__ slots,
    int64_t bn,
    int64_t D,
    const uint8_t* __restrict__ swa_base,
    int64_t swa_page_bytes,
    int64_t swa_page_size,
    const PagedKVAddr* swa_addr,
    const uint8_t* __restrict__ extra_base,
    int64_t extra_page_bytes,
    int64_t extra_page_size,
    const PagedKVAddr* extra_addr) {
  const int64_t KB = D / 32;
  const int64_t NB16 = (bn + 15) / 16;  // 1 or 2 sub-tiles of 16 tokens

  for (int64_t nb = 0; nb < 2; ++nb) {
    const int64_t n_start = nb * 16;
    const int64_t n_valid = std::clamp<int64_t>(bn - n_start, 0, 16);
    if (n_valid == 0) {
      // Zero-fill unused second 16-token half of K_vnni (V_vnni only read up to padded_bn)
      for (int64_t k2 = 0; k2 < D / 2; ++k2) {
        _mm512_storeu_si512(K_vnni + k2 * kBlockN * 2 + n_start * 2, _mm512_setzero_si512());
      }
      continue;
    }

    for (int64_t kb = 0; kb < KB; ++kb) {
      __m512i v[16];
      for (int64_t n = 0; n < n_valid; ++n) {
        const SlotRef sr = slots[n_start + n];
        if (sr.is_extra) {
          v[n] = load_kv_chunk32_bf16(extra_base, extra_page_bytes, extra_page_size, extra_addr, sr.slot, kb, D);
        } else {
          v[n] = load_kv_chunk32_bf16(swa_base, swa_page_bytes, swa_page_size, swa_addr, sr.slot, kb, D);
        }
      }
      for (int64_t n = n_valid; n < 16; ++n) {
        v[n] = _mm512_setzero_si512();
      }

      // Pack V_vnni: pairs of rows (2, 32) -> (32, 2)
      const int64_t n_pairs = (n_valid + 1) >> 1;
      for (int64_t p = 0; p < n_pairs; ++p) {
        auto [d0, d1] = transpose_2x32_16bit(v[2 * p], v[2 * p + 1]);
        at::BFloat16* v_dst = V_vnni + ((n_start >> 1) + p) * D * 2 + kb * 32 * 2;
        _mm512_storeu_si512(v_dst, d0);
        _mm512_storeu_si512(v_dst + 32, d1);
      }

      // Pack K_vnni: 16x16 transpose of 32-bit BF16 pairs -> [16, 16, 2]
      transpose_16x16_32bit(v);
      at::BFloat16* k_dst_base = K_vnni + (kb * 16) * kBlockN * 2 + n_start * 2;
      for (int64_t k = 0; k < 16; ++k) {
        _mm512_storeu_si512(k_dst_base + k * kBlockN * 2, v[k]);
      }
    }
  }
  UNUSED(NB16);
}

// Compute attention over a slice [slot_begin, slot_end) for one (t, h_tile) into (O_acc, m_arr, l_arr).
inline void run_amx_kv_slice(
    float* __restrict__ O_acc,     // [bh, D]
    float* __restrict__ m_arr,     // [bh]
    float* __restrict__ l_arr,     // [bh]
    const at::BFloat16* __restrict__ q_tile,  // [bh, D]
    const SlotRef* __restrict__ valid_slots,
    int64_t slot_begin,
    int64_t slot_end,
    int64_t bh,
    int64_t D,
    float sm_scale,
    const uint8_t* __restrict__ swa_base,
    int64_t swa_page_bytes,
    int64_t swa_page_size,
    const PagedKVAddr* swa_addr,
    const uint8_t* __restrict__ extra_base,
    int64_t extra_page_bytes,
    int64_t extra_page_size,
    const PagedKVAddr* extra_addr,
    at::BFloat16* __restrict__ K_vnni,
    at::BFloat16* __restrict__ V_vnni,
    float* __restrict__ S_buf,
    at::BFloat16* __restrict__ P_bf16) {
  using fVec = at::vec::Vectorized<float>;
  const __m512 scale_v = _mm512_set1_ps(sm_scale);
  const __m512 neg_inf_v = _mm512_set1_ps(-std::numeric_limits<float>::infinity());

  for (int64_t pos = slot_begin; pos < slot_end; pos += kBlockN) {
    const int64_t bn = std::min<int64_t>(kBlockN, slot_end - pos);

    // Prefetch next tile's KV rows
    if (pos + kBlockN < slot_end) {
      const int64_t pf_end = std::min<int64_t>(pos + 2 * kBlockN, slot_end);
      for (int64_t p = pos + kBlockN; p < pf_end; ++p) {
        const SlotRef sr = valid_slots[p];
        if (sr.is_extra) {
          prefetch_kv_row(extra_base, extra_page_bytes, extra_page_size, extra_addr, sr.slot, D);
        } else {
          prefetch_kv_row(swa_base, swa_page_bytes, swa_page_size, swa_addr, sr.slot, D);
        }
      }
    }

    pack_kv_tile_amx(
        K_vnni,
        V_vnni,
        valid_slots + pos,
        bn,
        D,
        swa_base,
        swa_page_bytes,
        swa_page_size,
        swa_addr,
        extra_base,
        extra_page_bytes,
        extra_page_size,
        extra_addr);

    // 1. AMX Q @ K^T -> S_buf [bh, kBlockN] float32
    at::native::cpublas::brgemm(
        /* M     */ bh,
        /* N     */ kBlockN,
        /* K     */ D,
        /* lda   */ D,
        /* ldb   */ kBlockN,
        /* ldc   */ kBlockN,
        /* add_C */ false,
        /* A     */ q_tile,
        /* B     */ K_vnni,
        /* C     */ S_buf);

    // 2. Vectorized block online softmax over bn scores per head
    const __mmask16 mask0 = (bn >= 16) ? static_cast<__mmask16>(0xFFFF) : static_cast<__mmask16>((1u << bn) - 1u);
    const __mmask16 mask1 = (bn <= 16) ? static_cast<__mmask16>(0)
                                       : ((bn >= 32) ? static_cast<__mmask16>(0xFFFF)
                                                     : static_cast<__mmask16>((1u << (bn - 16)) - 1u));

    for (int64_t hh = 0; hh < bh; ++hh) {
      float* s_row = S_buf + hh * kBlockN;
      __m512 s0 = _mm512_mask_mov_ps(neg_inf_v, mask0, _mm512_mul_ps(_mm512_load_ps(s_row), scale_v));
      __m512 s1 = _mm512_mask_mov_ps(neg_inf_v, mask1, _mm512_mul_ps(_mm512_load_ps(s_row + 16), scale_v));

      const float tile_max = _mm512_reduce_max_ps(_mm512_max_ps(s0, s1));
      const float m_prev = m_arr[hh];
      const float m_new = std::max(m_prev, tile_max);
      const float alpha = (m_prev == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(m_prev - m_new);

      const fVec m_new_v(m_new);
      __m512 p0 = _mm512_maskz_mov_ps(mask0, __m512((fVec(s0) - m_new_v).exp_u20()));
      __m512 p1 = _mm512_maskz_mov_ps(mask1, __m512((fVec(s1) - m_new_v).exp_u20()));

      const float tile_sum = _mm512_reduce_add_ps(_mm512_add_ps(p0, p1));
      l_arr[hh] = l_arr[hh] * alpha + tile_sum;
      m_arr[hh] = m_new;

      // Convert P [32] to BF16 for AMX P @ V
      __m512bh p_bf = _mm512_cvtne2ps_pbh(p1, p0);
      _mm512_store_si512(reinterpret_cast<__m512i*>(P_bf16 + hh * kBlockN), (__m512i)p_bf);

      // Rescale O_acc[hh, 0..D-1] *= alpha once per 32-token tile
      if (alpha != 1.0f) {
        float* o_row = O_acc + hh * D;
        if (alpha == 0.0f) {
          std::memset(o_row, 0, static_cast<size_t>(D) * sizeof(float));
        } else {
          const __m512 alpha_v = _mm512_set1_ps(alpha);
          for (int64_t d = 0; d < D; d += 16) {
            _mm512_store_ps(o_row + d, _mm512_mul_ps(_mm512_load_ps(o_row + d), alpha_v));
          }
        }
      }
    }

    // 3. AMX O_acc += P_bf16 @ V_vnni
    const int64_t padded_bn = ((bn + 1) >> 1) << 1;
    at::native::cpublas::brgemm(
        /* M     */ bh,
        /* N     */ D,
        /* K     */ padded_bn,
        /* lda   */ kBlockN,
        /* ldb   */ D,
        /* ldc   */ D,
        /* add_C */ true,
        /* A     */ P_bf16,
        /* B     */ V_vnni,
        /* C     */ O_acc);
  }
}

void sparse_attention_amx_bf16(
    at::BFloat16* __restrict__ out_ptr,
    const at::BFloat16* __restrict__ q_ptr,
    const uint8_t* __restrict__ swa_base,
    int64_t swa_rows,
    int64_t swa_page_bytes,
    int64_t swa_page_size,
    const PagedKVAddr* swa_addr,
    const uint8_t* __restrict__ extra_base,
    int64_t extra_rows,
    int64_t extra_page_bytes,
    int64_t extra_page_size,
    const PagedKVAddr* extra_addr,
    const int64_t* __restrict__ swa_slot_ptr,
    const int64_t* __restrict__ extra_slot_ptr,
    const float* __restrict__ sink_ptr,
    int64_t T,
    int64_t H,
    int64_t D,
    int64_t W,
    int64_t K_sp,
    float sm_scale) {
  using fVec = at::vec::Vectorized<float>;
  const int64_t num_h_tiles = (H + kHeadTile - 1) / kHeadTile;
  const int64_t num_threads = std::max<int64_t>(1, at::get_num_threads());
  const int64_t swa_max_slots = (swa_addr != nullptr) ? (swa_rows * swa_page_size) : swa_rows;
  const int64_t extra_max_slots = (extra_addr != nullptr) ? (extra_rows * extra_page_size) : extra_rows;

  // Compact valid slots per token once up front (small: <= T * (W + K_sp))
  const int64_t max_per_tok = W + K_sp;
  std::vector<SlotRef> compact_slots(static_cast<size_t>(T * max_per_tok));
  std::vector<int64_t> valid_counts(static_cast<size_t>(T), 0);
  int64_t max_valid = 0;

  if (T <= 4) {
    for (int64_t t = 0; t < T; ++t) {
      SlotRef* dst = compact_slots.data() + t * max_per_tok;
      int64_t cnt = 0;
      const int64_t* s_row = swa_slot_ptr + t * W;
      for (int64_t j = 0; j < W; ++j) {
        const int64_t slot = s_row[j];
        if (slot >= 0 && slot < swa_max_slots) {
          dst[cnt++] = {slot, 0};
        }
      }
      const int64_t* e_row = extra_slot_ptr + t * K_sp;
      for (int64_t j = 0; j < K_sp; ++j) {
        const int64_t slot = e_row[j];
        if (slot >= 0 && slot < extra_max_slots) {
          dst[cnt++] = {slot, 1};
        }
      }
      valid_counts[t] = cnt;
      max_valid = std::max(max_valid, cnt);
    }
  } else {
    at::parallel_for(0, T, 0, [&](int64_t begin, int64_t end) {
      for (int64_t t = begin; t < end; ++t) {
        SlotRef* dst = compact_slots.data() + t * max_per_tok;
        int64_t cnt = 0;
        const int64_t* s_row = swa_slot_ptr + t * W;
        for (int64_t j = 0; j < W; ++j) {
          const int64_t slot = s_row[j];
          if (slot >= 0 && slot < swa_max_slots) {
            dst[cnt++] = {slot, 0};
          }
        }
        const int64_t* e_row = extra_slot_ptr + t * K_sp;
        for (int64_t j = 0; j < K_sp; ++j) {
          const int64_t slot = e_row[j];
          if (slot >= 0 && slot < extra_max_slots) {
            dst[cnt++] = {slot, 1};
          }
        }
        valid_counts[t] = cnt;
      }
    });
    for (int64_t t = 0; t < T; ++t) {
      max_valid = std::max(max_valid, valid_counts[t]);
    }
  }

  // Decide Split-KV factor when T * num_h_tiles < num_threads (decode / small batch)
  int64_t num_splits = 1;
  const int64_t base_tasks = T * num_h_tiles;
  if (base_tasks < num_threads && max_valid > kBlockN) {
    const int64_t desired = (num_threads + base_tasks - 1) / base_tasks;
    const int64_t max_useful = (max_valid + kBlockN - 1) / kBlockN;
    num_splits = std::max<int64_t>(1, std::min(desired, max_useful));
  }

  if (num_splits == 1) {
    at::parallel_for(0, base_tasks, 1, [&](int64_t begin, int64_t end) {
      std::vector<float> O_acc(kHeadTile * D);
      std::vector<at::BFloat16> K_vnni(static_cast<size_t>((D / 2) * kBlockN * 2));
      std::vector<at::BFloat16> V_vnni(static_cast<size_t>((kBlockN / 2) * D * 2));
      alignas(64) float S_buf[kHeadTile * kBlockN];
      alignas(64) at::BFloat16 P_bf16[kHeadTile * kBlockN];
      float m_arr[kHeadTile];
      float l_arr[kHeadTile];

      for (int64_t task = begin; task < end; ++task) {
        const int64_t t = task / num_h_tiles;
        const int64_t h0 = (task % num_h_tiles) * kHeadTile;
        const int64_t bh = std::min(kHeadTile, H - h0);

        std::memset(O_acc.data(), 0, static_cast<size_t>(bh * D) * sizeof(float));
        for (int64_t hh = 0; hh < bh; ++hh) {
          const float s_init = sink_ptr[h0 + hh];
          if (std::isfinite(s_init)) {
            m_arr[hh] = s_init;
            l_arr[hh] = 1.0f;
          } else {
            m_arr[hh] = -std::numeric_limits<float>::infinity();
            l_arr[hh] = 0.0f;
          }
        }

        const int64_t cnt = valid_counts[t];
        if (cnt > 0) {
          run_amx_kv_slice(
              O_acc.data(),
              m_arr,
              l_arr,
              q_ptr + (t * H + h0) * D,
              compact_slots.data() + t * max_per_tok,
              0,
              cnt,
              bh,
              D,
              sm_scale,
              swa_base,
              swa_page_bytes,
              swa_page_size,
              swa_addr,
              extra_base,
              extra_page_bytes,
              extra_page_size,
              extra_addr,
              K_vnni.data(),
              V_vnni.data(),
              S_buf,
              P_bf16);
        }

        for (int64_t hh = 0; hh < bh; ++hh) {
          const float denom = l_arr[hh];
          const float inv_l = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
          const fVec inv_v(inv_l);
          const float* o_src = O_acc.data() + hh * D;
          at::BFloat16* o_dst = out_ptr + (t * H + h0 + hh) * D;
          for (int64_t d = 0; d < D; d += 32) {
            store_float_vec2(o_dst + d, fVec::loadu(o_src + d) * inv_v, fVec::loadu(o_src + d + 16) * inv_v);
          }
        }
      }
      at::native::cpublas::brgemm_release();
    });
    return;
  }

  // Split-KV FlashDecoding path: parallel over [T, num_h_tiles, num_splits]
  std::vector<float> split_O(static_cast<size_t>(T * num_splits * H * D), 0.0f);
  std::vector<float> split_m(static_cast<size_t>(T * num_splits * H), -std::numeric_limits<float>::infinity());
  std::vector<float> split_l(static_cast<size_t>(T * num_splits * H), 0.0f);

  const int64_t total_tasks = base_tasks * num_splits;
  at::parallel_for(0, total_tasks, 1, [&](int64_t begin, int64_t end) {
    std::vector<at::BFloat16> K_vnni(static_cast<size_t>((D / 2) * kBlockN * 2));
    std::vector<at::BFloat16> V_vnni(static_cast<size_t>((kBlockN / 2) * D * 2));
    alignas(64) float S_buf[kHeadTile * kBlockN];
    alignas(64) at::BFloat16 P_bf16[kHeadTile * kBlockN];
    alignas(64) float O_local[kHeadTile * 512];
    std::vector<float> O_dyn;

    for (int64_t task = begin; task < end; ++task) {
      const int64_t sp = task % num_splits;
      const int64_t th = task / num_splits;
      const int64_t t = th / num_h_tiles;
      const int64_t h0 = (th % num_h_tiles) * kHeadTile;
      const int64_t bh = std::min(kHeadTile, H - h0);

      const int64_t cnt = valid_counts[t];
      const int64_t chunk = ((cnt + num_splits - 1) / num_splits + kBlockN - 1) / kBlockN * kBlockN;
      const int64_t s_begin = std::min(cnt, sp * chunk);
      const int64_t s_end = std::min(cnt, s_begin + chunk);
      if (s_begin >= s_end) {
        continue;
      }

      float* o_ptr = nullptr;
      if (D <= 512) {
        o_ptr = O_local;
      } else {
        O_dyn.resize(static_cast<size_t>(bh * D));
        o_ptr = O_dyn.data();
      }
      std::memset(o_ptr, 0, static_cast<size_t>(bh * D) * sizeof(float));

      float m_arr[kHeadTile];
      float l_arr[kHeadTile];
      for (int64_t hh = 0; hh < bh; ++hh) {
        m_arr[hh] = -std::numeric_limits<float>::infinity();
        l_arr[hh] = 0.0f;
      }

      run_amx_kv_slice(
          o_ptr,
          m_arr,
          l_arr,
          q_ptr + (t * H + h0) * D,
          compact_slots.data() + t * max_per_tok,
          s_begin,
          s_end,
          bh,
          D,
          sm_scale,
          swa_base,
          swa_page_bytes,
          swa_page_size,
          swa_addr,
          extra_base,
          extra_page_bytes,
          extra_page_size,
          extra_addr,
          K_vnni.data(),
          V_vnni.data(),
          S_buf,
          P_bf16);

      const int64_t base_ml = (t * num_splits + sp) * H + h0;
      float* dst_o = split_O.data() + base_ml * D;
      std::memcpy(dst_o, o_ptr, static_cast<size_t>(bh * D) * sizeof(float));
      for (int64_t hh = 0; hh < bh; ++hh) {
        split_m[base_ml + hh] = m_arr[hh];
        split_l[base_ml + hh] = l_arr[hh];
      }
    }
    at::native::cpublas::brgemm_release();
  });

  // Merge splits across [T, H] with attn_sink
  at::parallel_for(0, T * H, 1, [&](int64_t begin, int64_t end) {
    std::vector<float> acc(static_cast<size_t>(D));
    for (int64_t idx = begin; idx < end; ++idx) {
      const int64_t t = idx / H;
      const int64_t h = idx % H;

      float m_max = sink_ptr[h];
      if (!std::isfinite(m_max)) {
        m_max = -std::numeric_limits<float>::infinity();
      }
      for (int64_t sp = 0; sp < num_splits; ++sp) {
        const float ms = split_m[(t * num_splits + sp) * H + h];
        if (ms > m_max) m_max = ms;
      }

      std::memset(acc.data(), 0, static_cast<size_t>(D) * sizeof(float));
      float l_tot = std::isfinite(sink_ptr[h]) ? std::exp(sink_ptr[h] - m_max) : 0.0f;

      for (int64_t sp = 0; sp < num_splits; ++sp) {
        const int64_t ml_idx = (t * num_splits + sp) * H + h;
        const float ls = split_l[ml_idx];
        if (ls <= 0.0f) continue;
        const float w = std::exp(split_m[ml_idx] - m_max);
        l_tot += ls * w;
        const __m512 w_v = _mm512_set1_ps(w);
        const float* src = split_O.data() + ml_idx * D;
        for (int64_t d = 0; d < D; d += 16) {
          __m512 a = _mm512_fmadd_ps(_mm512_loadu_ps(src + d), w_v, _mm512_loadu_ps(acc.data() + d));
          _mm512_storeu_ps(acc.data() + d, a);
        }
      }

      const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
      const fVec inv_v(inv_l);
      at::BFloat16* o_dst = out_ptr + idx * D;
      for (int64_t d = 0; d < D; d += 32) {
        store_float_vec2(o_dst + d, fVec::loadu(acc.data() + d) * inv_v, fVec::loadu(acc.data() + d + 16) * inv_v);
      }
    }
  });
}

#endif  // CPU_CAPABILITY_AVX512 && __AVX512BF16__

// Portable fallback for non-AVX512BF16 or FP32/FP16 inputs (also supports quantized uint8 caches).
inline void dequant_row_scalar(
    float* __restrict__ dst,
    const uint8_t* __restrict__ cache_base,
    int64_t page_bytes,
    int64_t page_size,
    const PagedKVAddr& addr,
    int64_t slot) {
  const auto& lut = e4m3_to_f32_lut();
  const int64_t page = slot / page_size;
  const int64_t off = slot % page_size;
  const uint8_t* page_ptr = cache_base + page * page_bytes;
  const uint8_t* data_row = page_ptr + off * addr.data_stride;
  const uint8_t* scale_row = page_ptr + addr.scale_base + off * addr.scale_stride;
  if (addr.is_fp4) {
    for (int64_t g = 0; g < 32; ++g) {
      const float s = lut[scale_row[g]];
      for (int64_t b = 0; b < 8; ++b) {
        const uint8_t byte_v = data_row[g * 8 + b];
        dst[g * 16 + 2 * b] = decode_e2m1_nibble(byte_v) * s;
        dst[g * 16 + 2 * b + 1] = decode_e2m1_nibble(byte_v >> 4) * s;
      }
    }
  } else {
    for (int64_t g = 0; g < 16; ++g) {
      const float s = ue8m0_to_float(scale_row[g]);
      for (int64_t i = 0; i < 32; ++i) {
        dst[g * 32 + i] = lut[data_row[g * 32 + i]] * s;
      }
    }
  }
}

}  // anonymous namespace

at::Tensor sparse_attention_cpu(
    const at::Tensor& q,
    const at::Tensor& swa_cache,
    const at::Tensor& extra_cache,
    const at::Tensor& swa_slots,
    const at::Tensor& extra_slots,
    const at::Tensor& attn_sink,
    double scaling,
    int64_t swa_page_size,
    int64_t swa_layout,
    int64_t extra_page_size,
    int64_t extra_layout) {
  CHECK_INPUT(q);
  CHECK_INPUT(swa_cache);
  CHECK_INPUT(extra_cache);
  TORCH_CHECK(q.dim() == 2 || q.dim() == 3, "q must be 2D or 3D");

  const int64_t H = attn_sink.numel();
  TORCH_CHECK(H > 0, "attn_sink must be non-empty");
  const int64_t T = q.size(0);
  const int64_t D = (q.dim() == 3) ? q.size(2) : (q.size(1) / H);
  if (q.dim() == 3) {
    CHECK_EQ(q.size(1), H);
  } else {
    CHECK_EQ(q.size(1), H * D);
  }

  at::Tensor out = at::empty_like(q);
  if (T == 0) {
    return out;
  }

  const bool is_quant_cache = (swa_page_size > 0);
  if (is_quant_cache) {
    CHECK_EQ(D, 512);
    CHECK_DIM(2, swa_cache);
    CHECK_DIM(2, extra_cache);
    TORCH_CHECK(swa_cache.scalar_type() == at::kByte, "quantized swa_cache must be uint8");
    TORCH_CHECK(extra_cache.scalar_type() == at::kByte, "quantized extra_cache must be uint8");
  } else {
    CHECK_EQ(swa_cache.size(-1), D);
    CHECK_EQ(extra_cache.size(-1), D);
    TORCH_CHECK(swa_cache.scalar_type() == extra_cache.scalar_type(), "cache dtype mismatch");
  }

  at::Tensor swa_idx = swa_slots.to(at::kLong).contiguous();
  at::Tensor extra_idx = extra_slots.to(at::kLong).contiguous();
  at::Tensor sink_f = attn_sink.to(at::kFloat).contiguous();

  const int64_t W = swa_idx.size(1);
  const int64_t K_sp = extra_idx.size(1);
  const int64_t* swa_slot_ptr = swa_idx.const_data_ptr<int64_t>();
  const int64_t* extra_slot_ptr = extra_idx.const_data_ptr<int64_t>();
  const float* sink_ptr = sink_f.const_data_ptr<float>();
  const float sm_scale = static_cast<float>(scaling);

#if defined(CPU_CAPABILITY_AVX512) && defined(__AVX512BF16__)
  if ((D % 32 == 0) && (is_quant_cache || swa_cache.scalar_type() == at::kBFloat16)) {
    at::Tensor q_bf16 = (q.scalar_type() == at::kBFloat16) ? q.contiguous() : q.to(at::kBFloat16).contiguous();
    at::Tensor out_bf16 = (out.scalar_type() == at::kBFloat16) ? out : at::empty_like(q_bf16);

    PagedKVAddr swa_addr_val{}, extra_addr_val{};
    const PagedKVAddr* swa_addr = nullptr;
    const PagedKVAddr* extra_addr = nullptr;
    if (is_quant_cache) {
      swa_addr_val = PagedKVAddr::from(swa_layout, swa_page_size);
      swa_addr = &swa_addr_val;
      if (extra_page_size > 0 && extra_layout > 0) {
        extra_addr_val = PagedKVAddr::from(extra_layout, extra_page_size);
        extra_addr = &extra_addr_val;
      } else {
        extra_addr = swa_addr;
        extra_page_size = swa_page_size;
      }
    }

    sparse_attention_amx_bf16(
        out_bf16.data_ptr<at::BFloat16>(),
        q_bf16.const_data_ptr<at::BFloat16>(),
        reinterpret_cast<const uint8_t*>(swa_cache.data_ptr()),
        swa_cache.size(0),
        swa_cache.stride(0) * swa_cache.element_size(),
        swa_page_size,
        swa_addr,
        reinterpret_cast<const uint8_t*>(extra_cache.data_ptr()),
        extra_cache.size(0),
        extra_cache.stride(0) * extra_cache.element_size(),
        extra_page_size,
        extra_addr,
        swa_slot_ptr,
        extra_slot_ptr,
        sink_ptr,
        T,
        H,
        D,
        W,
        K_sp,
        sm_scale);
    return (out.scalar_type() == out_bf16.scalar_type()) ? out_bf16 : out_bf16.to(out.scalar_type());
  }
#endif

  // Scalar / generic fallback
  at::Tensor q_f = q.to(at::kFloat).contiguous();
  at::Tensor out_f = at::empty_like(q_f);
  const float* q_ptr = q_f.const_data_ptr<float>();
  float* out_ptr = out_f.data_ptr<float>();
  at::Tensor swa_f, extra_f;
  PagedKVAddr swa_addr_val{}, extra_addr_val{};
  if (is_quant_cache) {
    swa_addr_val = PagedKVAddr::from(swa_layout, swa_page_size);
    extra_addr_val = (extra_page_size > 0 && extra_layout > 0)
                         ? PagedKVAddr::from(extra_layout, extra_page_size)
                         : swa_addr_val;
    if (extra_page_size <= 0) extra_page_size = swa_page_size;
  } else {
    swa_f = swa_cache.to(at::kFloat).contiguous();
    extra_f = extra_cache.to(at::kFloat).contiguous();
  }

  at::parallel_for(0, T * H, 1, [&](int64_t begin, int64_t end) {
    std::vector<float> acc(static_cast<size_t>(D));
    std::vector<float> kv_row(static_cast<size_t>(D));
    for (int64_t idx = begin; idx < end; ++idx) {
      const int64_t t = idx / H;
      const int64_t h = idx % H;
      const float* q_row = q_ptr + idx * D;
      std::fill(acc.begin(), acc.end(), 0.0f);
      float m_val = std::isfinite(sink_ptr[h]) ? sink_ptr[h] : -std::numeric_limits<float>::infinity();
      float l_val = std::isfinite(sink_ptr[h]) ? 1.0f : 0.0f;

      auto run = [&](bool is_extra, const int64_t* slots_row, int64_t num_slots) {
        const int64_t max_slots = is_quant_cache
                                      ? ((is_extra ? extra_cache.size(0) * extra_page_size : swa_cache.size(0) * swa_page_size))
                                      : (is_extra ? extra_f.size(0) : swa_f.size(0));
        for (int64_t j = 0; j < num_slots; ++j) {
          const int64_t slot = slots_row[j];
          if (slot < 0 || slot >= max_slots) continue;
          const float* kv_ptr = nullptr;
          if (is_quant_cache) {
            if (is_extra) {
              dequant_row_scalar(
                  kv_row.data(), extra_cache.const_data_ptr<uint8_t>(), extra_cache.stride(0), extra_page_size, extra_addr_val, slot);
            } else {
              dequant_row_scalar(
                  kv_row.data(), swa_cache.const_data_ptr<uint8_t>(), swa_cache.stride(0), swa_page_size, swa_addr_val, slot);
            }
            kv_ptr = kv_row.data();
          } else {
            kv_ptr = (is_extra ? extra_f.const_data_ptr<float>() : swa_f.const_data_ptr<float>()) + slot * D;
          }
          float dot = 0.0f;
          for (int64_t d = 0; d < D; ++d) dot += q_row[d] * kv_ptr[d];
          const float score = dot * sm_scale;
          if (score > m_val) {
            const float alpha = std::isinf(m_val) ? 0.0f : std::exp(m_val - score);
            l_val = l_val * alpha + 1.0f;
            m_val = score;
            for (int64_t d = 0; d < D; ++d) acc[d] = acc[d] * alpha + kv_ptr[d];
          } else {
            const float beta = std::exp(score - m_val);
            l_val += beta;
            for (int64_t d = 0; d < D; ++d) acc[d] += beta * kv_ptr[d];
          }
        }
      };
      run(false, swa_slot_ptr + t * W, W);
      if (K_sp > 0) run(true, extra_slot_ptr + t * K_sp, K_sp);
      const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
      for (int64_t d = 0; d < D; ++d) out_ptr[idx * D + d] = acc[d] * inv_l;
    }
  });
  return out_f.to(out.scalar_type());
}

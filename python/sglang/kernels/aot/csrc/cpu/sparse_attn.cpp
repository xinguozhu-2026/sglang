#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include "common.h"
#include "vec.h"

#if defined(__x86_64__) && defined(__AVX512BF16__) && defined(__AVX512BW__)
#include <immintrin.h>
#define SGLANG_CPU_HAS_AVX512_BF16 1
#else
#define SGLANG_CPU_HAS_AVX512_BF16 0
#endif

namespace {

#if SGLANG_CPU_HAS_AVX512_BF16
void sparse_attention_avx512_bf16(
    at::BFloat16* __restrict__ out_ptr,
    const at::BFloat16* __restrict__ q_ptr,
    const at::BFloat16* __restrict__ swa_ptr,
    const at::BFloat16* __restrict__ extra_ptr,
    const int64_t* __restrict__ swa_slot_ptr,
    const int64_t* __restrict__ extra_slot_ptr,
    const float* __restrict__ sink_ptr,
    int64_t T,
    int64_t H,
    int64_t D,
    int64_t W,
    int64_t K_sp,
    int64_t swa_rows,
    int64_t extra_rows,
    float sm_scale) {
  using fVec = at::vec::Vectorized<float>;
  constexpr int64_t kHeadTile = 16;
  const int64_t num_h_tiles = (H + kHeadTile - 1) / kHeadTile;

  at::parallel_for(0, T * num_h_tiles, 1, [&](int64_t begin, int64_t end) {
    std::vector<float> acc_tile(kHeadTile * D);
    std::vector<float> kv_f32(D);
    float m_arr[kHeadTile];
    float l_arr[kHeadTile];

    for (int64_t task = begin; task < end; ++task) {
      const int64_t t = task / num_h_tiles;
      const int64_t h0 = (task % num_h_tiles) * kHeadTile;
      const int64_t bh = std::min(kHeadTile, H - h0);

      std::fill(acc_tile.begin(), acc_tile.begin() + bh * D, 0.0f);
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

      auto run_branch =
          [&](const at::BFloat16* cache_base, int64_t max_rows, const int64_t* slots_row, int64_t num_slots) {
            for (int64_t j = 0; j < num_slots; ++j) {
              const int64_t slot = slots_row[j];
              if (slot < 0 || slot >= max_rows) {
                continue;
              }
              if (j + 2 < num_slots) {
                const int64_t pf_slot = slots_row[j + 2];
                if (pf_slot >= 0 && pf_slot < max_rows) {
                  const char* pf_base = reinterpret_cast<const char*>(cache_base + pf_slot * D);
                  for (int64_t off = 0; off < D * 2; off += 64) {
                    _mm_prefetch(pf_base + off, _MM_HINT_T0);
                  }
                }
              }

              const at::BFloat16* kv_src = cache_base + slot * D;
              float* kv_f = kv_f32.data();
              int64_t u = 0;
              for (; u + 32 <= D; u += 32) {
                __m512i raw = _mm512_loadu_si512(reinterpret_cast<const void*>(kv_src + u));
                __m256i lo16 = _mm512_castsi512_si256(raw);
                __m256i hi16 = _mm512_extracti64x4_epi64(raw, 1);
                __m512 f0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(lo16), 16));
                __m512 f1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(hi16), 16));
                _mm512_storeu_ps(kv_f + u, f0);
                _mm512_storeu_ps(kv_f + u + 16, f1);
              }
              for (; u < D; ++u) {
                kv_f[u] = static_cast<float>(kv_src[u]);
              }

              for (int64_t hh = 0; hh < bh; ++hh) {
                const at::BFloat16* q_src = q_ptr + (t * H + h0 + hh) * D;
                __m512 dot_acc = _mm512_setzero_ps();
                int64_t d = 0;
                for (; d + 32 <= D; d += 32) {
                  __m512bh q_bh = (__m512bh)_mm512_loadu_si512(reinterpret_cast<const void*>(q_src + d));
                  __m512bh k_bh = (__m512bh)_mm512_loadu_si512(reinterpret_cast<const void*>(kv_src + d));
                  dot_acc = _mm512_dpbf16_ps(dot_acc, q_bh, k_bh);
                }
                float dot = _mm512_reduce_add_ps(dot_acc);
                for (; d < D; ++d) {
                  dot += static_cast<float>(q_src[d]) * kv_f[d];
                }

                const float score = dot * sm_scale;
                const float m_prev = m_arr[hh];
                float* acc_f = acc_tile.data() + hh * D;
                if (score > m_prev) {
                  const float alpha = std::isinf(m_prev) ? 0.0f : std::exp(m_prev - score);
                  l_arr[hh] = l_arr[hh] * alpha + 1.0f;
                  m_arr[hh] = score;
                  const __m512 alpha_v = _mm512_set1_ps(alpha);
                  int64_t k = 0;
                  for (; k + 16 <= D; k += 16) {
                    __m512 av = _mm512_fmadd_ps(_mm512_loadu_ps(acc_f + k), alpha_v, _mm512_loadu_ps(kv_f + k));
                    _mm512_storeu_ps(acc_f + k, av);
                  }
                  for (; k < D; ++k) {
                    acc_f[k] = acc_f[k] * alpha + kv_f[k];
                  }
                } else {
                  const float beta = std::exp(score - m_prev);
                  l_arr[hh] += beta;
                  const __m512 beta_v = _mm512_set1_ps(beta);
                  int64_t k = 0;
                  for (; k + 16 <= D; k += 16) {
                    __m512 av = _mm512_fmadd_ps(_mm512_loadu_ps(kv_f + k), beta_v, _mm512_loadu_ps(acc_f + k));
                    _mm512_storeu_ps(acc_f + k, av);
                  }
                  for (; k < D; ++k) {
                    acc_f[k] += beta * kv_f[k];
                  }
                }
              }
            }
          };

      run_branch(swa_ptr, swa_rows, swa_slot_ptr + t * W, W);
      if (K_sp > 0) {
        run_branch(extra_ptr, extra_rows, extra_slot_ptr + t * K_sp, K_sp);
      }

      for (int64_t hh = 0; hh < bh; ++hh) {
        const float denom = l_arr[hh];
        const float inv_l = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        const fVec inv_v(inv_l);
        const float* acc_f = acc_tile.data() + hh * D;
        at::BFloat16* o_dst = out_ptr + (t * H + h0 + hh) * D;
        int64_t d = 0;
        for (; d + 32 <= D; d += 32) {
          fVec o0 = fVec::loadu(acc_f + d) * inv_v;
          fVec o1 = fVec::loadu(acc_f + d + 16) * inv_v;
          store_float_vec2(o_dst + d, o0, o1);
        }
        for (; d < D; ++d) {
          o_dst[d] = static_cast<at::BFloat16>(acc_f[d] * inv_l);
        }
      }
    }
  });
}
#endif

}  // anonymous namespace

at::Tensor sparse_attention_cpu(
    const at::Tensor& q,
    const at::Tensor& swa_cache,
    const at::Tensor& extra_cache,
    const at::Tensor& swa_slots,
    const at::Tensor& extra_slots,
    const at::Tensor& attn_sink,
    double scaling) {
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
  CHECK_EQ(swa_cache.size(-1), D);
  CHECK_EQ(extra_cache.size(-1), D);
  TORCH_CHECK(swa_cache.scalar_type() == extra_cache.scalar_type(), "cache dtype mismatch");

  at::Tensor out = at::empty_like(q);
  if (T == 0) {
    return out;
  }

  at::Tensor swa_idx = swa_slots.to(at::kLong).contiguous();
  at::Tensor extra_idx = extra_slots.to(at::kLong).contiguous();
  at::Tensor sink_f = attn_sink.to(at::kFloat).contiguous();
  at::Tensor q_matched =
      (q.scalar_type() == swa_cache.scalar_type()) ? q.contiguous() : q.to(swa_cache.scalar_type()).contiguous();
  at::Tensor out_matched = (out.scalar_type() == swa_cache.scalar_type()) ? out : at::empty_like(q_matched);

  const int64_t W = swa_idx.size(1);
  const int64_t K_sp = extra_idx.size(1);
  const int64_t swa_rows = swa_cache.size(0);
  const int64_t extra_rows = extra_cache.size(0);
  const int64_t* swa_slot_ptr = swa_idx.const_data_ptr<int64_t>();
  const int64_t* extra_slot_ptr = extra_idx.const_data_ptr<int64_t>();
  const float* sink_ptr = sink_f.const_data_ptr<float>();
  const float sm_scale = static_cast<float>(scaling);

#if SGLANG_CPU_HAS_AVX512_BF16
  if (swa_cache.scalar_type() == at::kBFloat16) {
    sparse_attention_avx512_bf16(
        out_matched.data_ptr<at::BFloat16>(),
        q_matched.const_data_ptr<at::BFloat16>(),
        swa_cache.const_data_ptr<at::BFloat16>(),
        extra_cache.const_data_ptr<at::BFloat16>(),
        swa_slot_ptr,
        extra_slot_ptr,
        sink_ptr,
        T,
        H,
        D,
        W,
        K_sp,
        swa_rows,
        extra_rows,
        sm_scale);
    return (out.scalar_type() == out_matched.scalar_type()) ? out_matched : out_matched.to(out.scalar_type());
  }
#endif

  constexpr int64_t kHeadTile = 8;
  const int64_t num_h_tiles = (H + kHeadTile - 1) / kHeadTile;

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::BFloat16, at::ScalarType::Half, swa_cache.scalar_type(), "sparse_attention_cpu", [&] {
        using fVec = at::vec::Vectorized<float>;
        constexpr int64_t kVec = fVec::size();
        const scalar_t* q_ptr = q_matched.const_data_ptr<scalar_t>();
        const scalar_t* swa_ptr = swa_cache.const_data_ptr<scalar_t>();
        const scalar_t* extra_ptr = extra_cache.const_data_ptr<scalar_t>();
        scalar_t* out_ptr = out_matched.data_ptr<scalar_t>();

        at::parallel_for(0, T * num_h_tiles, 1, [&](int64_t begin, int64_t end) {
          std::vector<float> q_tile(kHeadTile * D);
          std::vector<float> acc_tile(kHeadTile * D);
          std::vector<float> kv_row(D);
          float m_arr[kHeadTile];
          float l_arr[kHeadTile];

          for (int64_t task = begin; task < end; ++task) {
            const int64_t t = task / num_h_tiles;
            const int64_t h0 = (task % num_h_tiles) * kHeadTile;
            const int64_t bh = std::min(kHeadTile, H - h0);

            std::fill(acc_tile.begin(), acc_tile.begin() + bh * D, 0.0f);
            for (int64_t hh = 0; hh < bh; ++hh) {
              const scalar_t* q_src = q_ptr + (t * H + h0 + hh) * D;
              float* q_dst = q_tile.data() + hh * D;
              for (int64_t d = 0; d < D; ++d) {
                q_dst[d] = static_cast<float>(q_src[d]);
              }
              const float s_init = sink_ptr[h0 + hh];
              if (std::isfinite(s_init)) {
                m_arr[hh] = s_init;
                l_arr[hh] = 1.0f;
              } else {
                m_arr[hh] = -std::numeric_limits<float>::infinity();
                l_arr[hh] = 0.0f;
              }
            }

            auto accumulate_branch =
                [&](const scalar_t* cache_base, int64_t max_rows, const int64_t* slots_row, int64_t num_slots) {
                  for (int64_t j = 0; j < num_slots; ++j) {
                    const int64_t slot = slots_row[j];
                    if (slot < 0 || slot >= max_rows) {
                      continue;
                    }
                    const scalar_t* kv_src = cache_base + slot * D;
                    float* kv_f = kv_row.data();
                    for (int64_t d = 0; d < D; ++d) {
                      kv_f[d] = static_cast<float>(kv_src[d]);
                    }
                    for (int64_t hh = 0; hh < bh; ++hh) {
                      const float* q_f = q_tile.data() + hh * D;
                      float* acc_f = acc_tile.data() + hh * D;
                      fVec dot_v(0.0f);
                      int64_t d = 0;
                      for (; d + kVec <= D; d += kVec) {
                        dot_v = at::vec::fmadd(fVec::loadu(q_f + d), fVec::loadu(kv_f + d), dot_v);
                      }
                      float dot = at::vec::vec_reduce_all<float>([](fVec& x, fVec& y) { return x + y; }, dot_v);
                      for (; d < D; ++d) {
                        dot += q_f[d] * kv_f[d];
                      }
                      const float score = dot * sm_scale;
                      const float m_prev = m_arr[hh];
                      if (score > m_prev) {
                        const float alpha = std::isinf(m_prev) ? 0.0f : std::exp(m_prev - score);
                        l_arr[hh] = l_arr[hh] * alpha + 1.0f;
                        m_arr[hh] = score;
                        const fVec alpha_v(alpha);
                        int64_t k = 0;
                        for (; k + kVec <= D; k += kVec) {
                          fVec a_v = fVec::loadu(acc_f + k) * alpha_v + fVec::loadu(kv_f + k);
                          a_v.store(acc_f + k);
                        }
                        for (; k < D; ++k) {
                          acc_f[k] = acc_f[k] * alpha + kv_f[k];
                        }
                      } else {
                        const float beta = std::exp(score - m_prev);
                        l_arr[hh] += beta;
                        const fVec beta_v(beta);
                        int64_t k = 0;
                        for (; k + kVec <= D; k += kVec) {
                          fVec a_v = at::vec::fmadd(fVec::loadu(kv_f + k), beta_v, fVec::loadu(acc_f + k));
                          a_v.store(acc_f + k);
                        }
                        for (; k < D; ++k) {
                          acc_f[k] += beta * kv_f[k];
                        }
                      }
                    }
                  }
                };

            accumulate_branch(swa_ptr, swa_rows, swa_slot_ptr + t * W, W);
            if (K_sp > 0) {
              accumulate_branch(extra_ptr, extra_rows, extra_slot_ptr + t * K_sp, K_sp);
            }

            for (int64_t hh = 0; hh < bh; ++hh) {
              const float denom = l_arr[hh];
              const float inv_l = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
              const float* acc_f = acc_tile.data() + hh * D;
              scalar_t* o_dst = out_ptr + (t * H + h0 + hh) * D;
              for (int64_t d = 0; d < D; ++d) {
                o_dst[d] = static_cast<scalar_t>(acc_f[d] * inv_l);
              }
            }
          }
        });
      });

  return (out.scalar_type() == out_matched.scalar_type()) ? out_matched : out_matched.to(out.scalar_type());
}

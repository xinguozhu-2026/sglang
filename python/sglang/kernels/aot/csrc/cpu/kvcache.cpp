#include "common.h"
#include "vec.h"

namespace {

template <typename scalar_t>
inline void copy_stub(scalar_t* __restrict__ dst, const scalar_t* __restrict__ src, int size) {
  int d = 0;
#if defined(CPU_CAPABILITY_AVX512)
  using Vec = at::vec::Vectorized<scalar_t>;
  constexpr int kVecSize = Vec::size();

  for (; d <= size - kVecSize; d += kVecSize) {
    Vec data = Vec::loadu(src + d);
    data.store(dst + d);
  }
#endif
  for (; d < size; ++d) {
    dst[d] = src[d];
  }
}

template <typename scalar_t, typename index_t>
void store_cache_kernel_impl(
    const scalar_t* __restrict__ k,
    const scalar_t* __restrict__ v,
    scalar_t* __restrict__ k_cache,
    scalar_t* __restrict__ v_cache,
    const index_t* __restrict__ indices,
    int64_t batch_size,
    int64_t num_pages,
    int64_t row_dim,
    int64_t k_stride,
    int64_t v_stride,
    int64_t kc_stride,
    int64_t vc_stride) {
  at::parallel_for(0, batch_size, 0, [&](int64_t begin, int64_t end) {
    for (int64_t bs = begin; bs < end; ++bs) {
      const int64_t idx = static_cast<int64_t>(indices[bs]);
      const scalar_t* k_ptr = k + bs * k_stride;
      const scalar_t* v_ptr = v + bs * v_stride;
      scalar_t* kc_ptr = k_cache + idx * kc_stride;
      scalar_t* vc_ptr = v_cache + idx * vc_stride;
      copy_stub(kc_ptr, k_ptr, row_dim);
      copy_stub(vc_ptr, v_ptr, row_dim);
    }
  });
}

}  // anonymous namespace

// check tensor last two dimensions are contiguous
#define CHECK_LAST2_DIM_CONTIGUOUS(x, ndim)                                                 \
  do {                                                                                      \
    const auto& _x = (x);                                                                   \
    const auto _ndim = _x.dim();                                                            \
    const auto _strides = _x.strides();                                                     \
    const auto _sizes = _x.sizes();                                                         \
    TORCH_CHECK(_ndim == ndim, #x " must have " #ndim " dimensions");                       \
    TORCH_CHECK(                                                                            \
        _ndim >= 2 && _strides[_ndim - 1] == 1 && _strides[_ndim - 2] == _sizes[_ndim - 1], \
        #x " must be contiguous at the last two dimensions");                               \
  } while (0)

// [NB]: store_cache takes 3 dimension tensors,
//   This is to avoid the overhead of creating a new TensorImpl
//   from .view(-1, row_dim)
//
//   k       : [batch_size, num_heads, head_size] -> [batch_size, row_dim]
//   v       : [batch_size, num_heads, head_size] -> [batch_size, row_dim]
//   k_cache : [num_pages, num_heads, head_size] -> [num_pages, row_dim]
//   v_cache : [num_pages, num_heads, head_size] -> [num_pages, row_dim]
//   indices : [batch_size]
//
void store_cache_cpu(
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& k_cache,
    const at::Tensor& v_cache,
    const at::Tensor& indices,
    std::optional<int64_t> row_dim) {
  CHECK_LAST2_DIM_CONTIGUOUS(k, 3);
  CHECK_LAST2_DIM_CONTIGUOUS(v, 3);
  CHECK_LAST2_DIM_CONTIGUOUS(k_cache, 3);
  CHECK_LAST2_DIM_CONTIGUOUS(v_cache, 3);
  CHECK_INPUT(indices);

  int64_t batch_size = k.size(0);
  int64_t num_heads = k.size(1);
  int64_t head_size = k.size(2);
  int64_t num_pages = k_cache.size(0);
  int64_t row_dim_value = num_heads * head_size;
  if (row_dim.has_value()) {
    CHECK_EQ(row_dim.value(), row_dim_value);
  }
  CHECK_EQ(indices.size(0), batch_size);

  // strides: batch dimension (dim 0) stride in elements
  int64_t k_stride = k.stride(0);
  int64_t v_stride = v.stride(0);
  int64_t kc_stride = k_cache.stride(0);
  int64_t vc_stride = v_cache.stride(0);

  const auto dtype = k.scalar_type();
  TORCH_CHECK(
      dtype == v.scalar_type() && dtype == k_cache.scalar_type() && dtype == v_cache.scalar_type(),
      "store_cache_cpu: input tensors must have the same dtype");
  const auto index_dtype = indices.scalar_type();
  TORCH_CHECK(index_dtype == at::kLong || index_dtype == at::kInt, "indices must be int64 or int32");

  // dtype : [bfloat16, float16, uint8] for fp8 KV stored as uint8
  // index_dtype : [int64, int32]
  AT_DISPATCH_REDUCED_FLOATING_TYPES_AND(at::ScalarType::Byte, dtype, "store_cache_cpu", [&] {
    AT_DISPATCH_INDEX_TYPES(index_dtype, "store_cache_cpu_index", [&] {
      store_cache_kernel_impl<scalar_t, index_t>(
          k.data_ptr<scalar_t>(),
          v.data_ptr<scalar_t>(),
          k_cache.data_ptr<scalar_t>(),
          v_cache.data_ptr<scalar_t>(),
          indices.data_ptr<index_t>(),
          batch_size,
          num_pages,
          row_dim_value,
          k_stride,
          v_stride,
          kc_stride,
          vc_stride);
    });
  });
}

// CPU counterpart of the Triton kernel `copy_all_layer_kv_cache_tiled`:
// for every K/V buffer b, copy the slot rows `src_loc` to `tgt_loc`:
//   buf_b[tgt_loc[i], :] = buf_b[src_loc[i], :]  for i in [0, num_locs)
//
//   data_ptrs : [2 * layer_num] uint64; base address of each K/V buffer
//   strides   : [2 * layer_num] int64; bytes per slot row of each buffer
//   tgt_loc   : [num_locs] int64/int32 slot indices
//   src_loc   : [num_locs] int64/int32 slot indices
//
// Like the Triton kernel, the copy is safe when tgt_loc and src_loc overlap
// arbitrarily: all source rows of a buffer are staged before any target row
// of that buffer is written (gather then scatter).
void copy_all_layer_kv_cache_cpu(
    const at::Tensor& data_ptrs, const at::Tensor& strides, const at::Tensor& tgt_loc, const at::Tensor& src_loc) {
  CHECK_INPUT(data_ptrs);
  CHECK_INPUT(strides);
  CHECK_INPUT(tgt_loc);
  CHECK_INPUT(src_loc);
  CHECK_EQ(data_ptrs.scalar_type(), at::kUInt64);
  CHECK_EQ(strides.scalar_type(), at::kLong);
  CHECK_EQ(tgt_loc.scalar_type(), src_loc.scalar_type());

  int64_t num_bufs = data_ptrs.numel();
  CHECK_EQ(strides.numel(), num_bufs);
  int64_t num_locs = tgt_loc.numel();
  CHECK_EQ(src_loc.numel(), num_locs);
  if (num_bufs == 0 || num_locs == 0) {
    return;
  }

  const uint64_t* __restrict__ ptrs = reinterpret_cast<const uint64_t*>(data_ptrs.data_ptr());
  const int64_t* __restrict__ stride_ptr = strides.data_ptr<int64_t>();

  AT_DISPATCH_INDEX_TYPES(tgt_loc.scalar_type(), "copy_all_layer_kv_cache_cpu", [&] {
    const index_t* __restrict__ tgt_ptr = tgt_loc.data_ptr<index_t>();
    const index_t* __restrict__ src_ptr = src_loc.data_ptr<index_t>();

    at::parallel_for(0, num_bufs, 0, [&](int64_t begin, int64_t end) {
      std::vector<uint8_t> staging;
      for (int64_t b = begin; b < end; ++b) {
        uint8_t* base = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(ptrs[b]));
        const int64_t stride = stride_ptr[b];
        staging.resize(num_locs * stride);
        for (int64_t i = 0; i < num_locs; ++i) {
          std::memcpy(staging.data() + i * stride, base + src_ptr[i] * stride, stride);
        }
        for (int64_t i = 0; i < num_locs; ++i) {
          std::memcpy(base + tgt_ptr[i] * stride, staging.data() + i * stride, stride);
        }
      }
    });
  });
}

namespace {

inline float ue8m0_to_float(uint8_t exp_u8) {
  const uint32_t bits = (exp_u8 == 0) ? (1u << 22) : (static_cast<uint32_t>(exp_u8) << 23);
  float val;
  std::memcpy(&val, &bits, sizeof(float));
  return val;
}

inline uint8_t encode_e2m1_nibble(float v) {
  const uint8_t sign = std::signbit(v) ? 8u : 0u;
  const float ax = std::abs(v);
  uint8_t mag = 0u;
  if (ax > 5.0f) {
    mag = 7u;
  } else if (ax >= 3.5f) {
    mag = 6u;
  } else if (ax > 2.5f) {
    mag = 5u;
  } else if (ax >= 1.75f) {
    mag = 4u;
  } else if (ax > 1.25f) {
    mag = 3u;
  } else if (ax >= 0.75f) {
    mag = 2u;
  } else if (ax > 0.25f) {
    mag = 1u;
  }
  return sign | mag;
}

inline float decode_e2m1_nibble(uint8_t code) {
  static constexpr float kLut[16] = {
      0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  return kLut[code & 0x0Fu];
}

#if defined(CPU_CAPABILITY_AVX512)
// Encode 16 floats into 16 4-bit E2M1 codes (low 4 bits of each epi32 lane).
inline __m512i encode_e2m1_16_avx512(__m512 v) {
  const __m512 sign_mask_f = _mm512_set1_ps(-0.0f);
  const __m512 ax = _mm512_andnot_ps(sign_mask_f, v);
  const __m512i sign_bits = _mm512_srli_epi32(_mm512_castps_si512(v), 28);  // bit 3 = sign
  const __m512i sign = _mm512_and_si512(sign_bits, _mm512_set1_epi32(8));

  const __m512i one = _mm512_set1_epi32(1);
  __m512i mag = _mm512_setzero_si512();
  mag = _mm512_mask_add_epi32(mag, _mm512_cmp_ps_mask(ax, _mm512_set1_ps(0.25f), _CMP_GT_OQ), mag, one);
  mag = _mm512_mask_add_epi32(mag, _mm512_cmp_ps_mask(ax, _mm512_set1_ps(0.75f), _CMP_GE_OQ), mag, one);
  mag = _mm512_mask_add_epi32(mag, _mm512_cmp_ps_mask(ax, _mm512_set1_ps(1.25f), _CMP_GT_OQ), mag, one);
  mag = _mm512_mask_add_epi32(mag, _mm512_cmp_ps_mask(ax, _mm512_set1_ps(1.75f), _CMP_GE_OQ), mag, one);
  mag = _mm512_mask_add_epi32(mag, _mm512_cmp_ps_mask(ax, _mm512_set1_ps(2.5f), _CMP_GT_OQ), mag, one);
  mag = _mm512_mask_add_epi32(mag, _mm512_cmp_ps_mask(ax, _mm512_set1_ps(3.5f), _CMP_GE_OQ), mag, one);
  mag = _mm512_mask_add_epi32(mag, _mm512_cmp_ps_mask(ax, _mm512_set1_ps(5.0f), _CMP_GT_OQ), mag, one);
  return _mm512_or_si512(sign, mag);
}

// Pack 32 floats (two __m512 vectors) into 16 E2M1x2 bytes (even in low nibble, odd in high nibble).
inline void pack_e2m1_32_avx512(uint8_t* __restrict__ dst, __m512 v0, __m512 v1) {
  __m512i c0 = encode_e2m1_16_avx512(v0);
  __m512i c1 = encode_e2m1_16_avx512(v1);
  // Pair adjacent 32-bit lanes: even | (odd << 4)
  __m128i b0 = _mm512_cvtepi32_epi8(c0);  // 16 bytes: [c0_0..c0_15]
  __m128i b1 = _mm512_cvtepi32_epi8(c1);  // 16 bytes: [c1_0..c1_15]
  __m256i all = _mm256_set_m128i(b1, b0);
  const __m256i lo_mask = _mm256_set1_epi16(0x00FF);
  __m256i even = _mm256_and_si256(all, lo_mask);
  __m256i odd = _mm256_srli_epi16(all, 8);
  __m256i packed16 = _mm256_or_si256(even, _mm256_slli_epi16(odd, 4));
  __m128i packed8 = _mm256_cvtepi16_epi8(packed16);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), packed8);
}

// Dequantize 16 E2M1x2 bytes (= 32 values) with float scale to 32 BF16 values.
inline void dequant_e2m1_32_to_bf16_avx512(at::BFloat16* __restrict__ dst, const uint8_t* __restrict__ src, float scale) {
  static const __m512 kLut = _mm512_setr_ps(
      0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f);
  const __m512 vscale = _mm512_set1_ps(scale);
  __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
  __m256i u16 = _mm256_cvtepu8_epi16(raw);
  __m256i lo = _mm256_and_si256(u16, _mm256_set1_epi16(0x0F));
  __m256i hi = _mm256_srli_epi16(u16, 4);
  // Interleave lo and hi: [lo0, hi0, lo1, hi1, ...] -> 32 int16 -> two 16x int32 vectors
  __m256i inter_lo = _mm256_unpacklo_epi16(lo, hi);  // lanes 0..3 and 8..11
  __m256i inter_hi = _mm256_unpackhi_epi16(lo, hi);  // lanes 4..7 and 12..15
  __m256i idx0_16 = _mm256_permute2x128_si256(inter_lo, inter_hi, 0x20);  // elements 0..15
  __m256i idx1_16 = _mm256_permute2x128_si256(inter_lo, inter_hi, 0x31);  // elements 16..31
  __m512 f0 = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu16_epi32(idx0_16), kLut), vscale);
  __m512 f1 = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu16_epi32(idx1_16), kLut), vscale);
#if defined(__AVX512BF16__)
  __m512bh bf = _mm512_cvtne2ps_pbh(f1, f0);
  _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst), (__m512i)bf);
#else
  store_float_vec2(dst, at::vec::Vectorized<float>(f0), at::vec::Vectorized<float>(f1));
#endif
}
#endif

template <typename scalar_t>
void store_fp4_index_k_impl(
    const scalar_t* __restrict__ in_ptr,
    uint8_t* __restrict__ cache_ptr,
    const int64_t* __restrict__ loc_ptr,
    int64_t N,
    int64_t page_size,
    int64_t row_bytes,
    int64_t max_pages) {
  at::parallel_for(0, N, 0, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      const int64_t slot = loc_ptr[i];
      if (slot <= 0) {
        continue;
      }
      const int64_t page = slot / page_size;
      const int64_t off = slot % page_size;
      if (page >= max_pages) {
        continue;
      }
      const scalar_t* src = in_ptr + i * 128;
      uint8_t* dst_payload = cache_ptr + page * row_bytes + off * 64;
      uint8_t* dst_scale = cache_ptr + page * row_bytes + page_size * 64 + off * 4;

      for (int64_t blk = 0; blk < 4; ++blk) {
        const scalar_t* blk_src = src + blk * 32;
        uint8_t* blk_dst = dst_payload + blk * 16;
#if defined(CPU_CAPABILITY_AVX512)
        __m512 v0, v1;
        if constexpr (std::is_same_v<scalar_t, float>) {
          v0 = _mm512_loadu_ps(blk_src);
          v1 = _mm512_loadu_ps(blk_src + 16);
        } else if constexpr (is_reduced_floating_point_v<scalar_t>) {
          auto [f0, f1] = load_float_vec2(blk_src);
          v0 = __m512(f0);
          v1 = __m512(f1);
        } else {
          float tmp[32];
          for (int k = 0; k < 32; ++k) tmp[k] = static_cast<float>(blk_src[k]);
          v0 = _mm512_loadu_ps(tmp);
          v1 = _mm512_loadu_ps(tmp + 16);
        }
        const __m512 sign_mask = _mm512_set1_ps(-0.0f);
        const __m512 amax_v = _mm512_max_ps(_mm512_andnot_ps(sign_mask, v0), _mm512_andnot_ps(sign_mask, v1));
        const float amax = std::max(std::ldexp(1.0f, -126), _mm512_reduce_max_ps(amax_v));
        int32_t exp_i = static_cast<int32_t>(std::ceil(std::log2(amax / 6.0f))) + 127;
        exp_i = std::clamp(exp_i, 0, 254);
        const uint8_t exp_u8 = static_cast<uint8_t>(exp_i);
        dst_scale[blk] = exp_u8;
        const __m512 inv_v = _mm512_set1_ps(1.0f / ue8m0_to_float(exp_u8));
        pack_e2m1_32_avx512(blk_dst, _mm512_mul_ps(v0, inv_v), _mm512_mul_ps(v1, inv_v));
#else
        float amax = std::ldexp(1.0f, -126);
        for (int64_t k = 0; k < 32; ++k) {
          amax = std::max(amax, std::abs(static_cast<float>(blk_src[k])));
        }
        int32_t exp_i = static_cast<int32_t>(std::ceil(std::log2(amax / 6.0f))) + 127;
        exp_i = std::clamp(exp_i, 0, 254);
        const uint8_t exp_u8 = static_cast<uint8_t>(exp_i);
        dst_scale[blk] = exp_u8;
        const float inv_scale = 1.0f / ue8m0_to_float(exp_u8);
        for (int64_t b = 0; b < 16; ++b) {
          const float v0 = static_cast<float>(blk_src[2 * b]) * inv_scale;
          const float v1 = static_cast<float>(blk_src[2 * b + 1]) * inv_scale;
          blk_dst[b] = encode_e2m1_nibble(v0) | (encode_e2m1_nibble(v1) << 4);
        }
#endif
      }
    }
  });
}

}  // anonymous namespace

void store_fp4_index_k_cpu(const at::Tensor& input, at::Tensor& cache, const at::Tensor& loc, int64_t page_size) {
  CHECK_DIM(2, input);
  CHECK_DIM(2, cache);
  CHECK_EQ(input.size(1), 128);
  TORCH_CHECK(cache.scalar_type() == at::kByte, "cache must be uint8");
  const int64_t N = input.size(0);
  if (N == 0) {
    return;
  }

  at::Tensor in_c = input.contiguous();
  at::Tensor loc_i64 = loc.to(at::kLong).contiguous();
  const int64_t* loc_ptr = loc_i64.const_data_ptr<int64_t>();
  uint8_t* cache_ptr = cache.data_ptr<uint8_t>();
  const int64_t row_bytes = cache.stride(0);
  const int64_t max_pages = cache.size(0);

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::BFloat16, at::ScalarType::Half, in_c.scalar_type(), "store_fp4_index_k_cpu", [&] {
        store_fp4_index_k_impl<scalar_t>(
            in_c.const_data_ptr<scalar_t>(), cache_ptr, loc_ptr, N, page_size, row_bytes, max_pages);
      });
}

at::Tensor gather_dequant_fp4_index_k_cpu(const at::Tensor& cache, const at::Tensor& slots, int64_t page_size) {
  CHECK_DIM(2, cache);
  TORCH_CHECK(cache.scalar_type() == at::kByte, "cache must be uint8");
  at::Tensor slots_i64 = slots.to(at::kLong).contiguous();
  const int64_t N = slots_i64.numel();
  at::Tensor out = at::empty({N, 128}, cache.options().dtype(at::kBFloat16));
  if (N == 0) {
    return out;
  }

  const uint8_t* cache_ptr = cache.const_data_ptr<uint8_t>();
  const int64_t row_bytes = cache.stride(0);
  const int64_t max_pages = cache.size(0);
  const int64_t* slot_ptr = slots_i64.const_data_ptr<int64_t>();
  at::BFloat16* out_ptr = out.data_ptr<at::BFloat16>();

  at::parallel_for(0, N, 0, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      const int64_t slot = slot_ptr[i];
      at::BFloat16* dst = out_ptr + i * 128;
      if (slot < 0 || (slot / page_size) >= max_pages) {
        std::fill(dst, dst + 128, static_cast<at::BFloat16>(0.0f));
        continue;
      }
      const int64_t page = slot / page_size;
      const int64_t off = slot % page_size;
      const uint8_t* src_payload = cache_ptr + page * row_bytes + off * 64;
      const uint8_t* src_scale = cache_ptr + page * row_bytes + page_size * 64 + off * 4;
      for (int64_t blk = 0; blk < 4; ++blk) {
        const float scale = ue8m0_to_float(src_scale[blk]);
        const uint8_t* blk_src = src_payload + blk * 16;
        at::BFloat16* blk_dst = dst + blk * 32;
#if defined(CPU_CAPABILITY_AVX512)
        dequant_e2m1_32_to_bf16_avx512(blk_dst, blk_src, scale);
#else
        for (int64_t b = 0; b < 16; ++b) {
          const uint8_t byte_v = blk_src[b];
          blk_dst[2 * b] = static_cast<at::BFloat16>(decode_e2m1_nibble(byte_v) * scale);
          blk_dst[2 * b + 1] = static_cast<at::BFloat16>(decode_e2m1_nibble(byte_v >> 4) * scale);
        }
#endif
      }
    }
  });
  return out;
}

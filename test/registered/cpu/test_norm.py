import sys
from typing import Optional, Tuple, Union

import pytest
import sgl_kernel  # noqa: F401
import torch

from sglang.kernels.ops.layernorm.mhc import hc_split_sinkhorn, mhc_combine
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import make_non_contiguous, precision

register_cpu_ci(est_time=5, suite="extra-test-cpu-intel")
register_cpu_ci(est_time=10, suite="extra-test-cpu-arm64")

torch.manual_seed(1234)

DTYPES = [torch.float16, torch.bfloat16]
DTYPE_IDS = ["float16", "bfloat16"]
eps = 1e-6


class TestNorm:
    def _forward_native(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        variance_epsilon: float = eps,
        residual: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        orig_dtype = x.dtype
        x = x.to(torch.float32)
        if residual is not None:
            x = x + residual.to(torch.float32)
            residual = x.to(orig_dtype)

        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + variance_epsilon)
        x = x.to(orig_dtype) * weight
        if residual is None:
            return x
        else:
            return x, residual

    def _norm(self, x, eps):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)

    def _gemma3_rmsnorm_native(
        self, x: torch.Tensor, weight: torch.Tensor, variance_epsilon: float = eps
    ):
        output = self._norm(x.float(), variance_epsilon)
        output = output * (1.0 + weight.float())
        return output.type_as(x)

    def _gemma_rmsnorm_native(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        variance_epsilon: float = eps,
        residual: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        orig_dtype = x.dtype
        if residual is not None:
            x = x + residual
            residual = x

        x = x.float()
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + variance_epsilon)
        x = x * (1.0 + weight.float())
        x = x.to(orig_dtype)
        return x if residual is None else (x, residual)

    @pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
    @pytest.mark.parametrize("hidden_size", [2048, 512])
    @pytest.mark.parametrize("batch_size", [32, 121])
    def test_l2norm(self, batch_size, hidden_size, dtype):

        x = torch.randn([batch_size, hidden_size], dtype=dtype)
        fake_ones_weight = torch.ones(hidden_size, dtype=dtype)

        out = torch.ops.sgl_kernel.l2norm_cpu(x, eps)
        ref_out = self._forward_native(x, fake_ones_weight, eps)

        atol = rtol = precision[ref_out.dtype]
        torch.testing.assert_close(ref_out, out, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
    @pytest.mark.parametrize("hidden_size", [2048, 512])
    @pytest.mark.parametrize("batch_size", [32, 121])
    @pytest.mark.parametrize("seq_len", [None, 2], ids=["2d", "3d"])
    def test_rmsnorm(self, seq_len, batch_size, hidden_size, dtype):

        if seq_len is None:
            x = torch.randn([batch_size, hidden_size], dtype=dtype)
        else:
            x = torch.randn([batch_size, seq_len, hidden_size], dtype=dtype)
        x = make_non_contiguous(x)
        residual = torch.randn(x.shape, dtype=dtype)
        weight = torch.randn(hidden_size, dtype=dtype)

        out = torch.ops.sgl_kernel.rmsnorm_cpu(x, weight, eps)
        ref_out = self._forward_native(x, weight, eps)

        atol = rtol = precision[ref_out.dtype]
        torch.testing.assert_close(ref_out, out, atol=atol, rtol=rtol)

        ref_x = x.clone()
        ref_residual = residual.clone()

        torch.ops.sgl_kernel.fused_add_rmsnorm_cpu(x, residual, weight, eps)

        ref_x, ref_residual = self._forward_native(ref_x, weight, eps, ref_residual)

        torch.testing.assert_close(x, ref_x, atol=atol, rtol=rtol)
        torch.testing.assert_close(residual, ref_residual, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("shape", [(3, 33), (2, 3, 33)], ids=["2d", "3d"])
    def test_fused_add_rmsnorm_strided_residual(self, shape):
        """Updating every other residual row must preserve the rows in between."""
        dtype = torch.bfloat16
        generator = torch.Generator().manual_seed(0)
        x = torch.randn(shape, dtype=dtype, generator=generator)
        storage = torch.randn(
            *shape[:-1], 2, shape[-1], dtype=dtype, generator=generator
        )
        residual = storage[..., 1, :]
        untouched = storage[..., 0, :].clone()
        weight = torch.ones(shape[-1], dtype=dtype)
        expected, expected_residual = self._forward_native(x, weight, eps, residual)

        torch.ops.sgl_kernel.fused_add_rmsnorm_cpu(x, residual, weight, eps)

        torch.testing.assert_close(storage[..., 0, :], untouched, rtol=0, atol=0)
        torch.testing.assert_close(residual, expected_residual, rtol=0, atol=0)
        torch.testing.assert_close(
            x, expected, rtol=precision[dtype], atol=precision[dtype]
        )

    def test_fused_add_rmsnorm_rejects_strided_hidden_dimension(self):
        """Reject unsupported column strides before writing to the residual."""
        x = torch.ones(3, 33, dtype=torch.bfloat16)
        storage = torch.zeros(3, 66, dtype=x.dtype)
        with pytest.raises(RuntimeError, match="contiguous at last dimension"):
            torch.ops.sgl_kernel.fused_add_rmsnorm_cpu(
                x, storage[:, ::2], torch.ones(33, dtype=x.dtype), eps
            )
        assert torch.count_nonzero(storage) == 0

    @pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
    @pytest.mark.parametrize("hidden_size", [2048, 256, 33])
    @pytest.mark.parametrize("batch_size", [32, 121])
    def test_dual_residual_rmsnorm(self, batch_size, hidden_size, dtype):
        generator = torch.Generator().manual_seed(batch_size + hidden_size)
        x = make_non_contiguous(
            torch.randn(batch_size, hidden_size, dtype=dtype, generator=generator)
        )
        residual = make_non_contiguous(
            torch.randn(x.shape, dtype=dtype, generator=generator)
        )
        weight1 = torch.randn(hidden_size, dtype=dtype, generator=generator)
        weight2 = torch.randn(hidden_size, dtype=dtype, generator=generator)
        original_x, original_residual = x.clone(), residual.clone()

        expected_mid = residual + torch.nn.functional.rms_norm(
            x.float(), (hidden_size,), weight1.float(), eps
        ).to(dtype)
        expected_output = torch.nn.functional.rms_norm(
            expected_mid.float(), (hidden_size,), weight2.float(), eps
        ).to(dtype)
        output, mid = torch.ops.sgl_kernel.fused_dual_residual_rmsnorm_cpu(
            x, residual, weight1, weight2, eps
        )

        torch.testing.assert_close(
            mid, expected_mid, atol=precision[dtype], rtol=precision[dtype]
        )
        torch.testing.assert_close(
            output, expected_output, atol=precision[dtype], rtol=precision[dtype]
        )
        torch.testing.assert_close(x, original_x, atol=0, rtol=0)
        torch.testing.assert_close(residual, original_residual, atol=0, rtol=0)
        assert mid.data_ptr() != residual.data_ptr()
        assert output.data_ptr() != x.data_ptr()

    @pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
    @pytest.mark.parametrize("shape", [(0, 33), (1, 7), (5, 65)])
    def test_gemma_rmsnorm_residual_scalar(self, shape, dtype):
        generator = torch.Generator().manual_seed(1234)
        rows, hidden_size = shape
        x, residual = (
            torch.randn(
                (rows, hidden_size + padding), dtype=dtype, generator=generator
            )[:, :hidden_size]
            for padding in (3, 5)
        )
        weight = torch.randn(hidden_size, dtype=dtype, generator=generator)
        scalar = torch.tensor([0.625], dtype=dtype)
        epsilon = 0.125
        norm = self._norm(x.float(), epsilon) * weight.float()
        expected = ((norm + residual.float()) * scalar.float()).to(dtype)

        actual = torch.ops.sgl_kernel.gemma_rmsnorm_residual_scalar_cpu(
            x, weight, residual, scalar, epsilon
        )
        torch.testing.assert_close(
            actual, expected, atol=precision[dtype], rtol=precision[dtype]
        )

    @pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
    @pytest.mark.parametrize(
        "rows, head_dim, has_kv", [(1, 7, True), (5, 65, True), (5, 64, False)]
    )
    def test_gemma_qkv_rmsnorm(self, rows, head_dim, has_kv, dtype):
        generator = torch.Generator().manual_seed(1234)
        num_q_heads, num_kv_heads = 3, 2
        q_size = num_q_heads * head_dim
        kv_size = num_kv_heads * head_dim
        widths = (q_size, kv_size, kv_size, 3)
        packed = torch.randn(rows, sum(widths), dtype=dtype, generator=generator)
        q, k, v, _ = packed.split(widths, dim=-1)
        q_ref, k_ref, v_ref, padding_ref = packed.clone().split(widths, dim=-1)
        q_weight = torch.randn(head_dim, dtype=dtype, generator=generator)
        k_weight = torch.randn(head_dim, dtype=dtype, generator=generator)
        epsilon = 0.125

        q_ref.copy_(
            (
                self._norm(q_ref.reshape(rows, num_q_heads, head_dim).float(), epsilon)
                * q_weight.float()
            ).reshape_as(q_ref)
        )
        if has_kv:
            k_ref.copy_(
                (
                    self._norm(
                        k_ref.reshape(rows, num_kv_heads, head_dim).float(), epsilon
                    )
                    * k_weight.float()
                ).reshape_as(k_ref)
            )
            v_ref.copy_(
                self._norm(
                    v_ref.reshape(rows, num_kv_heads, head_dim).float(), epsilon
                ).reshape_as(v_ref)
            )

        torch.ops.sgl_kernel.gemma_qkv_rmsnorm_cpu(
            q,
            k if has_kv else None,
            v if has_kv else None,
            q_weight,
            k_weight if has_kv else None,
            num_q_heads,
            num_kv_heads,
            head_dim,
            epsilon,
        )

        torch.testing.assert_close(
            q, q_ref, atol=precision[dtype], rtol=precision[dtype]
        )
        if has_kv:
            torch.testing.assert_close(
                k, k_ref, atol=precision[dtype], rtol=precision[dtype]
            )
            torch.testing.assert_close(
                v, v_ref, atol=precision[dtype], rtol=precision[dtype]
            )
        else:
            torch.testing.assert_close(k, k_ref, atol=0, rtol=0)
            torch.testing.assert_close(v, v_ref, atol=0, rtol=0)
        torch.testing.assert_close(packed[:, -3:], padding_ref, atol=0, rtol=0)

    @pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
    @pytest.mark.parametrize("shape", [(0, 33), (1, 33), (5, 2048)])
    def test_gemma_dual_rmsnorm_residual_scalar(self, shape, dtype):
        generator = torch.Generator().manual_seed(1234)
        rows, hidden_size = shape
        x1, x2, residual = (
            torch.randn(
                (rows, hidden_size + padding), dtype=dtype, generator=generator
            )[:, :hidden_size]
            for padding in (3, 5, 7)
        )
        w1, w2, w3 = (
            torch.randn(hidden_size, dtype=dtype, generator=generator) for _ in range(3)
        )
        scalar = torch.tensor([0.625], dtype=dtype)
        eps1, eps2, eps3 = 0.125, 0.25, 0.375
        dense = self._norm(x1.float(), eps1) * w1.float()
        moe = self._norm(x2.float(), eps2) * w2.float()
        merged = dense + moe
        post_norm = self._norm(merged, eps3) * w3.float()
        expected = ((post_norm + residual.float()) * scalar.float()).to(dtype)

        actual = torch.ops.sgl_kernel.gemma_dual_rmsnorm_residual_scalar_cpu(
            x1, w1, x2, w2, w3, residual, scalar, eps1, eps2, eps3
        )
        torch.testing.assert_close(
            actual, expected, atol=precision[dtype], rtol=precision[dtype]
        )

    @pytest.mark.parametrize("dtype", [torch.bfloat16], ids=["bfloat16"])
    @pytest.mark.parametrize("hidden_size", [2048, 256, 33])
    @pytest.mark.parametrize("batch_size", [32, 121])
    def test_gemma_rmsnorm(self, batch_size, hidden_size, dtype):

        x = torch.randn([batch_size, hidden_size], dtype=dtype)
        x = make_non_contiguous(x)
        weight = torch.randn(hidden_size, dtype=dtype)

        out = torch.ops.sgl_kernel.gemma_rmsnorm_cpu(x, weight, eps)
        ref_out = self._gemma_rmsnorm_native(x, weight, eps)

        atol = rtol = precision[ref_out.dtype]
        torch.testing.assert_close(ref_out, out, atol=atol, rtol=rtol)

        ref_x = x.clone()
        residual = make_non_contiguous(
            torch.randn([batch_size, hidden_size], dtype=dtype)
        )
        ref_residual = residual.clone()

        torch.ops.sgl_kernel.gemma_fused_add_rmsnorm_cpu(x, residual, weight, eps)

        ref_x, ref_residual = self._gemma_rmsnorm_native(
            ref_x, weight, eps, ref_residual
        )

        torch.testing.assert_close(x, ref_x, atol=atol, rtol=rtol)
        torch.testing.assert_close(residual, ref_residual, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("dtype", [torch.bfloat16], ids=["bfloat16"])
    @pytest.mark.parametrize("hidden_size", [128, 256])
    @pytest.mark.parametrize("batch_size", [32, 121])
    def test_gemma3_rmsnorm(self, batch_size, hidden_size, dtype):
        x_list = [
            torch.randn([batch_size, hidden_size], dtype=dtype),
            torch.randn([batch_size, 16, 2, hidden_size], dtype=dtype),
        ]
        for x in x_list:
            x = make_non_contiguous(x)
            weight = torch.randn(hidden_size, dtype=dtype)
            out = torch.ops.sgl_kernel.gemma3_rmsnorm_cpu(x, weight, eps)
            ref_out = self._gemma3_rmsnorm_native(x, weight, eps)

            atol = rtol = precision[ref_out.dtype]
            torch.testing.assert_close(ref_out, out, atol=atol, rtol=rtol)

    def _gemma4_rmsnorm_native(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        variance_epsilon: float = eps,
        scale_shift: float = 0.0,
        with_scale: bool = True,
    ):
        output = self._norm(x.float(), variance_epsilon)
        if with_scale:
            output = output * (weight.float() + scale_shift)
        return output.type_as(x)

    @pytest.mark.parametrize("dtype", [torch.bfloat16], ids=["bfloat16"])
    @pytest.mark.parametrize("hidden_size", [128, 2048])
    @pytest.mark.parametrize("batch_size", [32, 121])
    @pytest.mark.parametrize("scale_shift", [0.0, 1.0], ids=["shift0.0", "shift1.0"])
    @pytest.mark.parametrize("with_scale", [True, False], ids=["scale", "no-scale"])
    def test_gemma4_rmsnorm(
        self, batch_size, hidden_size, dtype, scale_shift, with_scale
    ):
        x_list = [
            torch.randn([batch_size, hidden_size], dtype=dtype),
            torch.randn([batch_size, 4, hidden_size], dtype=dtype),
        ]

        for x in x_list:
            x = make_non_contiguous(x)
            weight = torch.randn(hidden_size, dtype=dtype)

            out = torch.ops.sgl_kernel.gemma4_rmsnorm_cpu(
                x, weight, eps, scale_shift, with_scale
            )
            ref_out = self._gemma4_rmsnorm_native(
                x, weight, eps, scale_shift, with_scale
            )

            atol = rtol = precision[ref_out.dtype]
            torch.testing.assert_close(ref_out, out, atol=atol, rtol=rtol)


class TestFusedRMSNormGated:
    def _forward_native(
        self,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        variance_epsilon: float = eps,
        gate: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        # Norm before gate
        hidden_states = hidden_states * torch.rsqrt(variance + variance_epsilon)
        hidden_states = weight * hidden_states.to(input_dtype)
        hidden_states = hidden_states * torch.nn.functional.silu(gate.to(torch.float32))

        return hidden_states.to(input_dtype)

    @pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
    @pytest.mark.parametrize("hidden_size", [64, 1024 + 13])
    @pytest.mark.parametrize("batch_size", [32, 121])
    def test_fused_rmsnorm_gated(self, batch_size, hidden_size, dtype):
        x = torch.randn([batch_size, hidden_size], dtype=dtype)
        x = make_non_contiguous(x)
        weight = torch.randn(hidden_size, dtype=dtype)
        gate = torch.randn([batch_size, hidden_size], dtype=dtype)

        out = torch.ops.sgl_kernel.fused_rmsnorm_gated_cpu(x, weight, gate, eps)
        ref_out = self._forward_native(x, weight, eps, gate)

        atol = rtol = precision[ref_out.dtype]
        torch.testing.assert_close(ref_out, out, atol=atol, rtol=rtol)


class TestFusedQKRMSNorm:
    @pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
    @pytest.mark.parametrize(
        "batch_size,q_size,k_size,v_size",
        [(1, 256, 64, 64), (17, 512, 128, 128)],
    )
    def test_fused_qk_rmsnorm(
        self, batch_size: int, q_size: int, k_size: int, v_size: int, dtype
    ):
        """Q and K split views must be normalized over their distinct full widths."""
        qkv = torch.randn([batch_size, q_size + k_size + v_size], dtype=dtype)
        q, k, _ = qkv.split([q_size, k_size, v_size], dim=-1)
        q_weight = torch.randn(q_size, dtype=dtype)
        k_weight = torch.randn(k_size, dtype=dtype)

        q_out, k_out = torch.ops.sgl_kernel.fused_qk_rmsnorm_cpu(
            q, k, q_weight, k_weight, eps
        )
        ref_q_out = TestNorm()._forward_native(q, q_weight, eps)
        ref_k_out = TestNorm()._forward_native(k, k_weight, eps)

        atol = rtol = precision[dtype]
        torch.testing.assert_close(q_out, ref_q_out, atol=atol, rtol=rtol)
        torch.testing.assert_close(k_out, ref_k_out, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
    @pytest.mark.parametrize(
        "batch_size,q_size,k_size,tp_world_size",
        [(1, 256, 64, 2), (17, 512, 128, 4)],
    )
    def test_fused_qk_rmsnorm_tp(
        self,
        batch_size: int,
        q_size: int,
        k_size: int,
        tp_world_size: int,
        dtype,
    ):
        q = torch.randn([batch_size, q_size], dtype=dtype)
        k = torch.randn([batch_size, k_size], dtype=dtype)
        q_weight = torch.randn(q_size, dtype=dtype)
        k_weight = torch.randn(k_size, dtype=dtype)

        q_shards = q.chunk(tp_world_size, dim=-1)
        k_shards = k.chunk(tp_world_size, dim=-1)
        q_weight_shards = q_weight.chunk(tp_world_size)
        k_weight_shards = k_weight.chunk(tp_world_size)
        local_sum_sq = [
            torch.ops.sgl_kernel.fused_qk_rmsnorm_sumsq_cpu(q_shard, k_shard)
            for q_shard, k_shard in zip(q_shards, k_shards)
        ]
        global_sum_sq = torch.stack(local_sum_sq).sum(dim=0)

        shard_outputs = [
            torch.ops.sgl_kernel.fused_qk_rmsnorm_apply_from_stats_cpu(
                q_shard,
                k_shard,
                q_weight_shard,
                k_weight_shard,
                global_sum_sq,
                tp_world_size,
                eps,
            )
            for q_shard, k_shard, q_weight_shard, k_weight_shard in zip(
                q_shards, k_shards, q_weight_shards, k_weight_shards
            )
        ]
        q_out = torch.cat([output[0] for output in shard_outputs], dim=-1)
        k_out = torch.cat([output[1] for output in shard_outputs], dim=-1)

        ref_q_out = TestNorm()._forward_native(q, q_weight, eps)
        ref_k_out = TestNorm()._forward_native(k, k_weight, eps)
        atol = rtol = precision[dtype]
        torch.testing.assert_close(q_out, ref_q_out, atol=atol, rtol=rtol)
        torch.testing.assert_close(k_out, ref_k_out, atol=atol, rtol=rtol)

        assert global_sum_sq.shape == (batch_size, 2)
        assert global_sum_sq.dtype == torch.float32


class TestLayerNorm:
    def _forward_native(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        variance_epsilon: float = eps,
        residual: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        orig_dtype = x.dtype
        x = x.to(torch.float32)
        if residual is not None:
            x = x + residual.to(torch.float32)
            residual = x.to(orig_dtype)

        variance, mean = torch.var_mean(x, dim=-1, keepdim=True, correction=0)
        x = (x - mean) * torch.rsqrt(variance + variance_epsilon)
        x = x * weight.to(torch.float32)
        if bias is not None:
            x = x + bias.to(torch.float32)
        x = x.to(orig_dtype)
        return x if residual is None else (x, residual)

    @pytest.mark.parametrize("hidden_size", [128, 133], ids=["fixed", "generic"])
    @pytest.mark.parametrize("ndim", [2, 3], ids=["2d", "3d"])
    @pytest.mark.parametrize(
        "input_dtype",
        [torch.float16, torch.bfloat16, torch.float32],
        ids=["input-fp16", "input-bf16", "input-fp32"],
    )
    @pytest.mark.parametrize(
        "parameter_dtype",
        [torch.float16, torch.bfloat16, torch.float32],
        ids=["parameter-fp16", "parameter-bf16", "parameter-fp32"],
    )
    @pytest.mark.parametrize("has_bias", [False, True], ids=["no-bias", "bias"])
    def test_layernorm(
        self,
        hidden_size: int,
        ndim: int,
        input_dtype: torch.dtype,
        parameter_dtype: torch.dtype,
        has_bias: bool,
    ) -> None:
        """CPU LayerNorm supports mixed input/parameter dtypes, but one parameter dtype."""
        shape = [8, hidden_size] if ndim == 2 else [8, 3, hidden_size]
        x = make_non_contiguous(torch.randn(shape, dtype=input_dtype))
        weight = torch.randn(hidden_size, dtype=parameter_dtype)
        bias = torch.randn(hidden_size, dtype=parameter_dtype) if has_bias else None

        output = torch.ops.sgl_kernel.layernorm_cpu(x, weight, bias, eps)
        expected = self._forward_native(x, weight, eps, bias=bias)

        assert output.dtype == input_dtype
        atol = rtol = precision[input_dtype]
        torch.testing.assert_close(output, expected, atol=atol, rtol=rtol)

        if input_dtype in DTYPES and parameter_dtype == input_dtype:
            residual = make_non_contiguous(torch.randn(shape, dtype=input_dtype))
            expected_residual = residual.clone()
            output = torch.ops.sgl_kernel.fused_add_layernorm_cpu(
                x, residual, weight, bias, eps
            )
            expected, expected_residual = self._forward_native(
                x, weight, eps, residual=expected_residual, bias=bias
            )

            torch.testing.assert_close(output, expected, atol=atol, rtol=rtol)
            torch.testing.assert_close(
                residual, expected_residual, atol=atol, rtol=rtol
            )

    def test_layernorm_rejects_mismatched_parameter_dtypes(self) -> None:
        hidden_size = 128
        x = torch.randn(8, hidden_size, dtype=torch.bfloat16)
        weight = torch.randn(hidden_size, dtype=torch.bfloat16)
        bias = torch.randn(hidden_size, dtype=torch.float32)

        with pytest.raises(RuntimeError, match="bias dtype to match weight dtype"):
            torch.ops.sgl_kernel.layernorm_cpu(x, weight, bias, eps)


class TestFusedQKGemmaRMSNorm:
    def _gemma_rmsnorm_per_head_native(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        head_dim: int,
        variance_epsilon: float = eps,
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.to(torch.float32).reshape(-1, head_dim)
        variance = x_f.pow(2).mean(dim=-1, keepdim=True)
        x_f = x_f * torch.rsqrt(variance + variance_epsilon)
        x_f = x_f * (1.0 + weight.to(torch.float32))
        return x_f.to(orig_dtype).reshape_as(x)

    @pytest.mark.parametrize("dtype", [torch.bfloat16], ids=["bfloat16"])
    @pytest.mark.parametrize(
        "batch_size,num_head,num_head_kv,head_dim",
        [
            (8, 4, 2, 128),
            (17, 8, 2, 64),
            (5, 3, 1, 96),
        ],
    )
    def test_fused_qk_gemma_rmsnorm(
        self, batch_size: int, num_head: int, num_head_kv: int, head_dim: int, dtype
    ):
        q = torch.randn([batch_size, num_head * head_dim], dtype=dtype)
        k = torch.randn([batch_size, num_head_kv * head_dim], dtype=dtype)

        # Keep last dim contiguous but make base storage non-contiguous to stress stride handling.
        q = make_non_contiguous(q)
        k = make_non_contiguous(k)

        q_weight = torch.randn(head_dim, dtype=dtype)
        k_weight = torch.randn(head_dim, dtype=dtype)

        q_out, k_out = torch.ops.sgl_kernel.fused_qk_gemma_rmsnorm_cpu(
            q, k, q_weight, k_weight, eps, head_dim
        )

        ref_q_out = self._gemma_rmsnorm_per_head_native(q, q_weight, head_dim, eps)
        ref_k_out = self._gemma_rmsnorm_per_head_native(k, k_weight, head_dim, eps)

        atol = rtol = precision[ref_q_out.dtype]
        torch.testing.assert_close(q_out, ref_q_out, atol=atol, rtol=rtol)
        torch.testing.assert_close(k_out, ref_k_out, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("dtype", [torch.bfloat16], ids=["bfloat16"])
    @pytest.mark.parametrize(
        "batch_size,num_head,num_head_kv,head_dim",
        [
            (8, 4, 2, 128),
            (17, 8, 2, 64),
            (5, 3, 1, 96),
        ],
    )
    def test_fused_qk_gemma_rmsnorm_with_gate(
        self, batch_size: int, num_head: int, num_head_kv: int, head_dim: int, dtype
    ):
        q = torch.randn([batch_size, num_head, head_dim], dtype=dtype)
        gate = torch.randn([batch_size, num_head, head_dim], dtype=dtype)
        q_gate = torch.cat((q, gate), dim=-1).reshape(
            batch_size, num_head * head_dim * 2
        )
        k = torch.randn([batch_size, num_head_kv * head_dim], dtype=dtype)

        q_gate = make_non_contiguous(q_gate)
        k = make_non_contiguous(k)

        q_weight = torch.randn(head_dim, dtype=dtype)
        k_weight = torch.randn(head_dim, dtype=dtype)

        q_out, k_out, gate_out = (
            torch.ops.sgl_kernel.fused_qk_gemma_rmsnorm_with_gate_cpu(
                q_gate, k, q_weight, k_weight, eps, head_dim, num_head
            )
        )

        ref_q_out = self._gemma_rmsnorm_per_head_native(q, q_weight, head_dim, eps)
        ref_k_out = self._gemma_rmsnorm_per_head_native(k, k_weight, head_dim, eps)

        atol = rtol = precision[ref_q_out.dtype]
        torch.testing.assert_close(
            q_out, ref_q_out.reshape(-1, head_dim), atol=atol, rtol=rtol
        )
        torch.testing.assert_close(
            k_out, ref_k_out.reshape(-1, head_dim), atol=atol, rtol=rtol
        )
        torch.testing.assert_close(
            gate_out, gate.reshape(-1, head_dim), atol=atol, rtol=rtol
        )


class TestFusedQKNorm:
    def _norm_per_head_native(
        self, x: torch.Tensor, weight: torch.Tensor, head_dim: int, eps: float
    ):
        out = x.reshape(-1, head_dim).float()
        out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + eps)
        out = out * weight.float()
        return out.to(x.dtype).reshape(x.shape)

    @pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
    @pytest.mark.parametrize(
        "batch_size,num_head,num_head_kv,head_dim",
        [
            (1, 16, 2, 128),
            (9, 8, 1, 64),
            (256, 16, 2, 128),
            (4109, 3, 1, 96),
        ],
    )
    def test_fused_qk_norm(
        self, batch_size: int, num_head: int, num_head_kv: int, head_dim: int, dtype
    ):
        q_size = num_head * head_dim
        kv_size = num_head_kv * head_dim
        qkv = torch.randn([batch_size, q_size + 2 * kv_size], dtype=dtype)
        q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
        v_before = v.clone()

        q_weight = torch.randn(head_dim, dtype=dtype)
        k_weight = torch.randn(head_dim, dtype=dtype)

        ref_q_out = self._norm_per_head_native(q, q_weight, head_dim, eps)
        ref_k_out = self._norm_per_head_native(k, k_weight, head_dim, eps)

        torch.ops.sgl_kernel.fused_qk_norm_cpu(q, k, q_weight, k_weight, eps)

        atol = rtol = precision[dtype]
        torch.testing.assert_close(q, ref_q_out, atol=atol, rtol=rtol)
        torch.testing.assert_close(k, ref_k_out, atol=atol, rtol=rtol)
        # The in-place write must not spill past the q/k head rows into V.
        torch.testing.assert_close(v, v_before, atol=0, rtol=0)

    @pytest.mark.parametrize("dtype", [torch.bfloat16], ids=["bfloat16"])
    @pytest.mark.parametrize("is_neox", [False, True], ids=["interleaved", "neox"])
    @pytest.mark.parametrize(
        "num_head,num_head_kv,head_dim", [(16, 2, 64), (8, 1, 128)]
    )
    def test_fused_qk_norm_rope(
        self,
        dtype,
        is_neox: bool,
        num_head: int,
        num_head_kv: int,
        head_dim: int,
    ):
        batch_size = 3
        q_size = num_head * head_dim
        kv_size = num_head_kv * head_dim
        q = torch.randn([batch_size, q_size], dtype=dtype)
        k = torch.randn([batch_size, kv_size], dtype=dtype)
        q_weight = torch.randn(head_dim, dtype=dtype)
        k_weight = torch.randn(head_dim, dtype=dtype)
        position_ids = torch.arange(batch_size, dtype=torch.int32)
        base = 10000.0

        half = head_dim // 2
        freqs = base ** (-2.0 * torch.arange(half, dtype=torch.float32) / head_dim)
        theta = position_ids.to(torch.float32)[:, None] * freqs[None, :]
        cos_sin_cache = torch.cat([torch.cos(theta), torch.sin(theta)], dim=-1).to(
            dtype
        )

        def apply_rope(x: torch.Tensor) -> torch.Tensor:
            rows = x.reshape(batch_size, -1, head_dim).float()
            # Use the same quantized cache as the kernel, with FP32 arithmetic.
            cache = cos_sin_cache[position_ids.long()].float()
            cos = cache[:, None, :half]
            sin = cache[:, None, half:]
            if is_neox:
                x0, y0 = rows[..., :half], rows[..., half:]
                rotated = torch.cat([x0 * cos - y0 * sin, y0 * cos + x0 * sin], dim=-1)
            else:
                x0, y0 = rows[..., 0::2], rows[..., 1::2]
                rotated = torch.stack(
                    [x0 * cos - y0 * sin, y0 * cos + x0 * sin], dim=-1
                ).flatten(-2)
            return rotated.to(x.dtype).reshape_as(x)

        ref_q = apply_rope(self._norm_per_head_native(q, q_weight, head_dim, eps))
        ref_k = apply_rope(self._norm_per_head_native(k, k_weight, head_dim, eps))

        torch.ops.sgl_kernel.fused_qk_norm_rope_cpu(
            q,
            k,
            q_weight,
            k_weight,
            eps,
            is_neox,
            position_ids,
            cos_sin_cache,
            head_dim,
        )

        atol = rtol = precision[dtype]
        torch.testing.assert_close(q, ref_q, atol=atol, rtol=rtol)
        torch.testing.assert_close(k, ref_k, atol=atol, rtol=rtol)


class TestDeepseekV4MHC:
    def test_cpu_rope_round_trip_preserves_strided_storage(self):
        """RoPE updates only selected heads, including non-vector-aligned tails."""
        generator = torch.Generator().manual_seed(31)
        storage = torch.randn(3, 4, 70, generator=generator)
        original = storage.clone()
        view = storage[:, ::2]
        freqs = torch.polar(torch.ones(8, 3), torch.randn(8, 3, generator=generator))
        positions = torch.tensor([0, 3, 7])
        torch.ops.sgl_kernel.rmsnorm_rope_cpu(
            view, None, freqs, positions, None, False
        )
        torch.testing.assert_close(storage[:, 1::2], original[:, 1::2])
        torch.testing.assert_close(view[..., :-6], original[:, ::2, :-6])
        torch.ops.sgl_kernel.rmsnorm_rope_cpu(
            view, None, freqs, positions, None, True
        )
        torch.testing.assert_close(storage, original)
        with pytest.raises(RuntimeError, match="position out of range"):
            torch.ops.sgl_kernel.rmsnorm_rope_cpu(
                view, None, freqs, torch.tensor([0, 3, 8]), None, False
            )

    def test_cpu_load_skips_gpu_mhc_prewarm(self):
        """CPU loading must not enter GPU-only JIT prewarm."""
        from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM

        model = DeepseekV4ForCausalLM.__new__(DeepseekV4ForCausalLM)
        torch.nn.Module.__init__(model)
        model._mhc_prewarmed_at_load = False
        model._prewarm_mhc_kernels()
        assert model._mhc_prewarmed_at_load

    def test_mhc_orientation_and_float_accumulation(self):
        """Post-mix consumes input streams by columns, not by rows."""
        generator = torch.Generator().manual_seed(7)
        mixes = torch.randn(3, 1, 24, generator=generator)
        pre, post, comb = hc_split_sinkhorn(
            mixes, torch.tensor([0.3, 0.7, 0.9]), torch.zeros(24)
        )
        torch.testing.assert_close(pre, (mixes[..., :4] * 0.3).sigmoid() + 1e-6)
        torch.testing.assert_close(post, (mixes[..., 4:8] * 0.7).sigmoid() * 2)
        expected_comb = (mixes[..., 8:].view(3, 1, 4, 4) * 0.9).softmax(-1) + 1e-6
        expected_comb = expected_comb / (expected_comb.sum(-2, keepdim=True) + 1e-6)
        for _ in range(19):
            expected_comb = expected_comb / (expected_comb.sum(-1, keepdim=True) + 1e-6)
            expected_comb = expected_comb / (expected_comb.sum(-2, keepdim=True) + 1e-6)
        torch.testing.assert_close(comb, expected_comb)
        torch.testing.assert_close(comb.sum(-2), torch.ones(3, 1, 4), atol=2e-6, rtol=0)
        torch.testing.assert_close(comb.sum(-1), torch.ones(3, 1, 4), atol=2e-6, rtol=0)
        residual = torch.randn(3, 4, 128, generator=generator).bfloat16()
        x = mhc_combine(residual.flatten(1), pre[:, 0], 4, torch.bfloat16)
        torch.testing.assert_close(
            x, (residual.float() * pre[:, 0, :, None]).sum(1).bfloat16()
        )
        actual = torch.ops.sgl_kernel.mhc_post_cpu(
            x, residual, post[:, 0].contiguous(), comb[:, 0].contiguous()
        )
        expected = (
            torch.bmm(comb[:, 0].transpose(1, 2), residual.float())
            + post[:, 0, :, None] * x.float()[:, None]
        ).bfloat16()
        torch.testing.assert_close(actual, expected)

    def test_csa2_sparse_attention_avx512_bf16_and_fp4_indexer(self):
        """Verify Xeon AVX512-BF16 CSA2 kernel (D=512, multi-tile H=24) and FP4 indexer pack/dequant."""
        generator = torch.Generator().manual_seed(42)
        t, h, d = 4, 24, 512
        q = torch.randn(t, h, d, generator=generator, dtype=torch.bfloat16)
        swa_cache = torch.randn(32, d, generator=generator, dtype=torch.bfloat16)
        extra_cache = torch.randn(24, d, generator=generator, dtype=torch.bfloat16)
        swa_slots = torch.tensor(
            ((1, 2, 5, -1), (3, 7, 8, 9), (4, -1, -1, -1), (-1, -1, -1, -1)),
            dtype=torch.long,
        )
        extra_slots = torch.tensor(
            ((0, 6, 11), (2, -1, 15), (-1, -1, -1), (-1, -1, -1)),
            dtype=torch.long,
        )
        attn_sink = torch.randn(h, generator=generator, dtype=torch.float32)
        scale = d**-0.5

        actual = torch.ops.sgl_kernel.sparse_attention_cpu(
            q, swa_cache, extra_cache, swa_slots, extra_slots, attn_sink, scale
        )
        expected = torch.zeros_like(q, dtype=torch.float32)
        for row in range(t):
            s_valid = swa_slots.select(0, row)[swa_slots.select(0, row) >= 0]
            e_valid = extra_slots.select(0, row)[extra_slots.select(0, row) >= 0]
            kv_cat = torch.cat(
                (swa_cache[s_valid], extra_cache[e_valid]), dim=0
            ).float()
            logits = (q.select(0, row).float() @ kv_cat.t()) * scale
            logits_with_sink = torch.cat((logits, attn_sink[:, None]), dim=-1)
            probs = logits_with_sink.softmax(dim=-1)[:, :-1]
            expected[row] = probs @ kv_cat
        torch.testing.assert_close(actual.float(), expected, atol=2e-2, rtol=2e-2)

        page_size = 64
        cache = torch.zeros((2, page_size * 68), dtype=torch.uint8)
        raw_k = torch.tensor((0.0, 0.5, -1.5, 6.0), dtype=torch.bfloat16).repeat(3, 32)
        locs = torch.tensor((1, 65, -1), dtype=torch.int64)
        torch.ops.sgl_kernel.store_fp4_index_k_cpu(raw_k, cache, locs, page_size)
        restored = torch.ops.sgl_kernel.gather_dequant_fp4_index_k_cpu(
            cache, torch.tensor((1, 65), dtype=torch.int64), page_size
        )
        torch.testing.assert_close(restored, raw_k[:2], atol=0, rtol=0)

    @pytest.mark.parametrize("interleaved", [False, True])
    def test_v41_paged_kv_quant_parity_and_amx_sparse_attention(self, interleaved):
        """Verify bit-exact CUDA parity for V41 MXFP8 / V41_FP4 KV stores and AMX Split-KV attention."""
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
        from sglang.test.kernels.deepseek_v4.dsv41_kv_quant_reference import (
            dequantize_k_cache_v41,
            dequantize_k_cache_v41_fp4,
            interleave_pages,
            quantize_k_cache_v41,
            quantize_k_cache_v41_fp4,
        )

        gen = torch.Generator().manual_seed(123)
        num_pages, page_size, d = 3, 64, 512
        n_tok = num_pages * page_size
        raw = (torch.randn(n_tok, d, generator=gen) * 2.5).bfloat16()
        locs = torch.arange(n_tok, dtype=torch.int64)

        # 1. MXFP8 (V41 / V41_NEW) bit-exact check vs CUDA oracle
        swa_layout = KVLayout.V41_NEW if interleaved else KVLayout.V41
        swa_cache = torch.zeros((num_pages, swa_layout.page_bytes(page_size)), dtype=torch.uint8)
        torch.ops.sgl_kernel.store_paged_kv_cpu(
            raw, swa_cache, locs, page_size, swa_layout.layout_id, None
        )
        ref_swa = quantize_k_cache_v41(raw.view(num_pages, page_size, d), swa_layout.page_bytes(page_size))
        if interleaved:
            ref_swa = interleave_pages(ref_swa, page_size, 512, 16)
        torch.testing.assert_close(swa_cache, ref_swa, atol=0, rtol=0)

        # 2. FP4 (V41_FP4 / V41_FP4_NEW) bit-exact check vs CUDA oracle
        fp4_layout = KVLayout.V41_FP4_NEW if interleaved else KVLayout.V41_FP4
        fp4_cache = torch.zeros((num_pages, fp4_layout.page_bytes(page_size)), dtype=torch.uint8)
        torch.ops.sgl_kernel.store_paged_kv_cpu(
            raw, fp4_cache, locs, page_size, fp4_layout.layout_id, None
        )
        ref_fp4 = quantize_k_cache_v41_fp4(raw.view(num_pages, page_size, d), fp4_layout.page_bytes(page_size))
        if interleaved:
            ref_fp4 = interleave_pages(ref_fp4, page_size, 256, 32)
        torch.testing.assert_close(fp4_cache, ref_fp4, atol=0, rtol=0)

        # 3. Fused rmsnorm + rope + store (with query rope)
        kv_in = torch.randn(5, d, generator=gen, dtype=torch.bfloat16)
        kv_w = torch.randn(d, generator=gen, dtype=torch.bfloat16)
        freqs = torch.polar(torch.ones(16, 32), torch.randn(16, 32, generator=gen))
        positions = torch.tensor([0, 3, 5, 11, 15], dtype=torch.int64)
        out_loc = torch.tensor([1, 2, -1, 65, 130], dtype=torch.int64)
        q_in = torch.randn(5, 12, d, generator=gen, dtype=torch.bfloat16)
        q_ref = q_in.clone()
        fused_cache = torch.zeros_like(swa_cache)
        torch.ops.sgl_kernel.rmsnorm_rope_store_kv_cpu(
            kv_in, kv_w, 1e-6, torch.view_as_real(freqs).flatten(-2).contiguous(),
            positions, out_loc, fused_cache, page_size, swa_layout.layout_id, q_in,
        )
        torch.ops.sgl_kernel.apply_rotary_emb_cpu(
            q_ref[..., -64:], None, torch.view_as_real(freqs).flatten(-2).contiguous(), positions, False
        )
        torch.testing.assert_close(q_in, q_ref, atol=1e-2, rtol=1e-2)
        kv_ref = kv_in.float().clone()
        torch.ops.sgl_kernel.rmsnorm_rope_cpu(kv_ref, kv_w, freqs, positions, 1e-6, False)
        ref_fused = torch.zeros_like(swa_cache)
        torch.ops.sgl_kernel.store_paged_kv_cpu(
            kv_ref, ref_fused, out_loc, page_size, swa_layout.layout_id, None
        )
        torch.testing.assert_close(fused_cache, ref_fused, atol=0, rtol=0)

        # 4. Quantized AMX + Split-KV sparse attention (T=1 decode & T=5 prefill, H=12, W=96, K_sp=160)
        swa_deq = dequantize_k_cache_v41(
            quantize_k_cache_v41(raw.view(num_pages, page_size, d)), page_size
        ).view(-1, d).float()
        fp4_deq = dequantize_k_cache_v41_fp4(
            quantize_k_cache_v41_fp4(raw.view(num_pages, page_size, d)), page_size
        ).view(-1, d).float()

        for t in (1, 5):
            h = 12
            q_t = torch.randn(t, h, d, generator=gen, dtype=torch.bfloat16) * 0.5
            swa_s = torch.randint(0, n_tok, (t, 96), generator=gen, dtype=torch.long)
            swa_s[:, -5:] = -1
            ext_s = torch.randint(0, n_tok, (t, 160), generator=gen, dtype=torch.long)
            ext_s[:, -7:] = -1
            sink = torch.randn(h, generator=gen, dtype=torch.float32)
            scale = d**-0.5
            actual = torch.ops.sgl_kernel.sparse_attention_cpu(
                q_t,
                swa_cache,
                fp4_cache,
                swa_s,
                ext_s,
                sink,
                scale,
                page_size,
                swa_layout.layout_id,
                page_size,
                fp4_layout.layout_id,
            )
            expected = torch.zeros_like(q_t, dtype=torch.float32)
            for row in range(t):
                sv = swa_s[row][swa_s[row] >= 0]
                ev = ext_s[row][ext_s[row] >= 0]
                kv_cat = torch.cat((swa_deq[sv], fp4_deq[ev]), dim=0)
                logits = (q_t[row].float() @ kv_cat.t()) * scale
                probs = torch.cat((logits, sink[:, None]), dim=-1).softmax(dim=-1)[:, :-1]
                expected[row] = probs @ kv_cat
            torch.testing.assert_close(actual.float(), expected, atol=2e-2, rtol=2e-2)

    def test_fp4_indexer_logits_amx_and_rope_fake_quant_fp4(self):
        """Verify fused AMX MXFP4 indexer logits (68B/tok) and AVX512 rope_fake_quant_fp4."""
        from sglang.kernels.ops.quantization.fp4_fake_quant import (
            fake_quant_compressed_kv,
            fake_quant_fp4,
        )
        from sglang.srt.layers.attention.dsv4.dsv41_sparse import rope_tail

        gen = torch.Generator().manual_seed(99)
        page_size = 64
        num_pages = 10
        n_keys = 517
        cache = torch.zeros((num_pages, page_size * 68), dtype=torch.uint8)
        raw_k = torch.randn(n_keys, 128, generator=gen, dtype=torch.bfloat16)
        locs = torch.arange(1, n_keys + 1, dtype=torch.int64)
        torch.ops.sgl_kernel.store_fp4_index_k_cpu(raw_k, cache, locs, page_size)
        deq_k = torch.ops.sgl_kernel.gather_dequant_fp4_index_k_cpu(cache, locs, page_size)

        for t in (1, 19):
            q = torch.randn(t, 32, 128, generator=gen, dtype=torch.bfloat16) * 0.5
            w = torch.randn(t, 32, generator=gen, dtype=torch.bfloat16)
            actual = torch.ops.sgl_kernel.fp4_indexer_logits_cpu(
                q, w, cache, locs, page_size
            )
            dots = torch.einsum("bhd,nd->bhn", q.float(), deq_k.float())
            expected = (dots.relu() * w.float().unsqueeze(-1)).sum(dim=1)
            torch.testing.assert_close(actual, expected, atol=2e-1, rtol=2e-2)

        # Verify rope_fake_quant_fp4_cpu for both indexer (per-32 UE8M0) and compressed KV (per-16 E4M3)
        freqs = torch.polar(torch.ones(16, 32), torch.randn(16, 32, generator=gen))
        positions = torch.tensor([0, 4, 9, 15], dtype=torch.int64)
        x_q = torch.randn(4, 32, 128, generator=gen, dtype=torch.bfloat16)
        actual_q = torch.ops.sgl_kernel.rope_fake_quant_fp4_cpu(
            x_q, freqs, 64, False, positions
        )
        expected_q = fake_quant_fp4(rope_tail(x_q, freqs[positions], 64))
        torch.testing.assert_close(actual_q, expected_q, atol=0, rtol=0)

        x_c = torch.randn(4, 512, generator=gen, dtype=torch.bfloat16)
        actual_c = torch.ops.sgl_kernel.rope_fake_quant_fp4_cpu(
            x_c, freqs[positions], 64, True, None
        )
        expected_c = fake_quant_compressed_kv(rope_tail(x_c, freqs[positions], 64))
        torch.testing.assert_close(actual_c, expected_c, atol=0, rtol=0)



    def test_hc_mix_stats_sinkhorn_cpu(self):
        from sglang.kernels.ops.layernorm.mhc import hc_mix_stats_sinkhorn

        torch.manual_seed(0)
        K, H = 4, 256
        D = K * H
        mix_hc = 2 * K + K * K
        fn = torch.randn(mix_hc, D, dtype=torch.float32) * 0.05
        scale = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32)
        base = torch.randn(mix_hc, dtype=torch.float32) * 0.1
        for M in [1, 3, 5, 17]:
            x = torch.randn(M, D, dtype=torch.bfloat16)
            xf = x.float()
            rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-20)
            mixes = torch.nn.functional.linear(xf, fn) * rsqrt
            pre_ref, post_ref, comb_ref = torch.ops.sgl_kernel.hc_split_sinkhorn_cpu(
                mixes, scale, base, K, 20, 1e-6
            )
            pre, post, comb = hc_mix_stats_sinkhorn(
                x, fn, scale, base, K, 20, 1e-20, 1e-6
            )
            torch.testing.assert_close(pre, pre_ref, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(post, post_ref, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(comb, comb_ref, atol=1e-5, rtol=1e-5)



    def test_indexer_select_topk_cpu(self):
        from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
            candidate_block_mask,
            select_candidate_block_ids,
        )

        torch.manual_seed(0)
        T, L, bs, topk_blocks, topk = 32, 200, 8, 12, 32
        scores = torch.randn(T, L, dtype=torch.float32)
        slots = torch.randperm(L * 2, dtype=torch.long)[:L] + 10
        lengths = torch.randint(1, L + 1, (T,), dtype=torch.long)

        sel_src, pub_src = torch.ops.sgl_kernel.indexer_select_topk_cpu(
            scores, slots, lengths, topk, None, bs, topk_blocks
        )
        sel_cons, _ = torch.ops.sgl_kernel.indexer_select_topk_cpu(
            scores, slots, lengths, topk, pub_src, bs, 0
        )
        for r in range(T):
            ln = int(lengths[r])
            sc = scores[r, :ln]
            ref_pub = select_candidate_block_ids(
                sc.unsqueeze(0), ln, topk_blocks=topk_blocks, block_size=bs
            ).select(0, 0)
            assert set(pub_src[r][pub_src[r] >= 0].tolist()) == set(
                ref_pub[ref_pub >= 0].tolist()
            )
            cnt = min(topk, ln)
            ref_sel = slots[sc.topk(cnt, sorted=False).indices]
            assert set(sel_src[r][sel_src[r] >= 0].tolist()) == set(ref_sel.tolist())

            allowed = candidate_block_mask(pub_src[r], width=ln, block_size=bs)
            sc_m = sc.masked_fill(~allowed, -torch.inf)
            ref_idx = sc_m.topk(cnt, sorted=False).indices
            ref_chosen = slots[ref_idx].masked_fill(~sc_m[ref_idx].isfinite(), -1)
            assert set(sel_cons[r][sel_cons[r] >= 0].tolist()) == set(
                ref_chosen[ref_chosen >= 0].tolist()
            )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))

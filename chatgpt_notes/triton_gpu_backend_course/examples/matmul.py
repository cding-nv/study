import torch

import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config(
            {"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 16, "GROUP_SIZE_M": 8},
            num_warps=4,
        ),
        triton.Config(
            {"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_SIZE_M": 8},
            num_warps=4,
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_SIZE_M": 8},
            num_warps=4,
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_SIZE_M": 8},
            num_warps=8,
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_SIZE_M": 8},
            num_warps=8,
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 32, "GROUP_SIZE_M": 8},
            num_warps=8,
        ),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def matmul_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    bias_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    FUSE_BIAS_RELU: tl.constexpr,
):
    # One program computes one BLOCK_M x BLOCK_N tile of C.
    pid = tl.program_id(axis=0)
    num_tiles_m = tl.cdiv(M, BLOCK_M)
    num_tiles_n = tl.cdiv(N, BLOCK_N)

    # Visit GROUP_SIZE_M rows of tiles before moving to the next N group.
    # The last group may contain fewer than GROUP_SIZE_M tile rows.
    num_tiles_in_group = GROUP_SIZE_M * num_tiles_n
    group_id = pid // num_tiles_in_group
    first_tile_m = group_id * GROUP_SIZE_M
    group_size_m = tl.minimum(num_tiles_m - first_tile_m, GROUP_SIZE_M)
    pid_in_group = pid % num_tiles_in_group
    pid_m = first_tile_m + (pid_in_group % group_size_m)
    pid_n = pid_in_group // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # Each iteration consumes A[:, k:k+BLOCK_K] and B[k:k+BLOCK_K, :].
    for k_start in range(0, K, BLOCK_K):
        a = tl.load(
            a_ptrs,
            mask=(offs_m[:, None] < M) & (k_start + offs_k[None, :] < K),
            other=0.0,
        )
        b = tl.load(
            b_ptrs,
            mask=(k_start + offs_k[:, None] < K) & (offs_n[None, :] < N),
            other=0.0,
        )
        accumulator = tl.dot(a, b, accumulator)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # Epilogue fusion happens while the FP32 accumulator is still in registers.
    if FUSE_BIAS_RELU:
        bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0)
        accumulator += bias[None, :]
        accumulator = tl.maximum(accumulator, 0.0)

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)


def _matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    assert a.is_cuda and b.is_cuda
    assert a.ndim == 2 and b.ndim == 2
    assert a.shape[1] == b.shape[0]
    assert a.dtype == torch.float16 and b.dtype == torch.float16

    M, K = a.shape
    _, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=torch.float16)
    fuse_bias_relu = bias is not None
    if fuse_bias_relu:
        assert bias.is_cuda and bias.device == a.device
        assert bias.ndim == 1 and bias.shape[0] == N
        assert bias.dtype == torch.float16

    # bias_ptr is ignored when FUSE_BIAS_RELU=False, so c is a safe dummy pointer.
    bias_arg = bias if fuse_bias_relu else c

    # The grid depends on the BLOCK_M/BLOCK_N values selected by autotune.
    grid = lambda meta: (
        triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),
    )

    matmul_kernel[grid](
        a,
        b,
        c,
        bias_arg,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        FUSE_BIAS_RELU=fuse_bias_relu,
    )
    return c


def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _matmul(a, b, bias=None)


def fused_matmul_bias_relu(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    return _matmul(a, b, bias=bias)


def test_correctness():
    torch.manual_seed(0)
    for M, N, K in [(32, 64, 32), (65, 97, 33), (128, 256, 128)]:
        a = torch.randn((M, K), device="cuda", dtype=torch.float16)
        b = torch.randn((K, N), device="cuda", dtype=torch.float16)
        actual = matmul(a, b)
        expected = torch.matmul(a, b)
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
        max_diff = (actual - expected).abs().max().item()
        print(
            f"M={M:3d}, N={N:3d}, K={K:3d}, max_diff={max_diff:.3e}, "
            f"selected={matmul_kernel.best_config}"
        )

        bias = torch.randn((N,), device="cuda", dtype=torch.float16)
        actual_fused = fused_matmul_bias_relu(a, b, bias)
        expected_fused = torch.relu(torch.matmul(a, b) + bias)
        torch.testing.assert_close(actual_fused, expected_fused, rtol=1e-2, atol=1e-2)
        fused_max_diff = (actual_fused - expected_fused).abs().max().item()
        print(f"  bias+ReLU max_diff={fused_max_diff:.3e}")


if __name__ == "__main__":
    test_correctness()

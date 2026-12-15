import torch

import triton
import triton.language as tl


@triton.jit
def rmsnorm_kernel(
    x_ptr,
    weight_ptr,
    output_ptr,
    n_cols: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # One program normalizes one row.
    row = tl.program_id(axis=0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    row_start = row * n_cols
    x = tl.load(x_ptr + row_start + cols, mask=mask, other=0.0)

    # Accumulate the variance in FP32 even when the input is FP16.
    x_f32 = x.to(tl.float32)
    mean_square = tl.sum(x_f32 * x_f32, axis=0) / n_cols
    inv_rms = tl.rsqrt(mean_square + eps)

    weight = tl.load(weight_ptr + cols, mask=mask, other=0.0)
    output = x_f32 * inv_rms * weight
    tl.store(output_ptr + row_start + cols, output, mask=mask)


def rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    assert x.is_cuda and weight.is_cuda
    assert x.ndim == 2
    assert weight.ndim == 1 and weight.shape[0] == x.shape[1]
    assert x.dtype == torch.float16 and weight.dtype == torch.float16

    n_rows, n_cols = x.shape
    block_size = triton.next_power_of_2(n_cols)
    num_warps = 4 if block_size <= 2048 else 8
    output = torch.empty_like(x)

    rmsnorm_kernel[(n_rows,)](
        x,
        weight,
        output,
        n_cols=n_cols,
        eps=eps,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return output


def torch_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    x_f32 = x.float()
    inv_rms = torch.rsqrt(x_f32.square().mean(dim=1, keepdim=True) + eps)
    return (x_f32 * inv_rms * weight.float()).to(x.dtype)


def test_correctness():
    torch.manual_seed(0)
    eps = 1e-6
    for n_rows, n_cols in [(17, 257), (8, 1024), (5, 4096)]:
        x = torch.randn((n_rows, n_cols), device="cuda", dtype=torch.float16)
        weight = torch.randn((n_cols,), device="cuda", dtype=torch.float16)

        actual = rmsnorm(x, weight, eps)
        expected = torch_rmsnorm(x, weight, eps)
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
        max_diff = (actual - expected).abs().max().item()
        print(
            f"rows={n_rows:2d}, cols={n_cols:4d}, "
            f"block={triton.next_power_of_2(n_cols):4d}, max_diff={max_diff:.3e}"
        )


if __name__ == "__main__":
    test_correctness()

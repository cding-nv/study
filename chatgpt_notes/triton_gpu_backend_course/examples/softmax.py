import torch

import triton
import triton.language as tl


@triton.jit
def softmax_kernel(
    x_ptr,
    output_ptr,
    n_cols,
    stride_x_row,
    stride_output_row,
    BLOCK_SIZE: tl.constexpr,
):
    # One program computes one row of softmax.
    row = tl.program_id(axis=0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    x = tl.load(
        x_ptr + row * stride_x_row + cols,
        mask=mask,
        other=-float("inf"),
    )
    x = x - tl.max(x, axis=0)  # numerical stability
    numerator = tl.exp(x)
    denominator = tl.sum(numerator, axis=0)
    result = numerator / denominator

    tl.store(
        output_ptr + row * stride_output_row + cols,
        result,
        mask=mask,
    )


def softmax(x: torch.Tensor, output: torch.Tensor, num_warps: int = 4):
    assert x.is_cuda and output.is_cuda
    assert x.ndim == 2 and x.shape == output.shape
    assert x.stride(1) == 1 and output.stride(1) == 1

    n_rows, n_cols = x.shape
    block_size = triton.next_power_of_2(n_cols)
    softmax_kernel[(n_rows,)](
        x,
        output,
        n_cols,
        x.stride(0),
        output.stride(0),
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )


def test_correctness():
    torch.manual_seed(0)
    for rows, cols in [(1, 1), (4, 127), (257, 513), (128, 1024)]:
        x = torch.randn((rows, cols), device="cuda", dtype=torch.float32) * 20
        if cols > 1:
            x[0, 0] = 10000.0
            x[0, 1] = 9999.0

        actual = torch.empty_like(x)
        softmax(x, actual)
        expected = torch.softmax(x, dim=1)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)

        max_diff = torch.max(torch.abs(actual - expected)).item()
        row_sum_error = torch.max(torch.abs(actual.sum(dim=1) - 1.0)).item()
        print(
            f"shape=({rows:3d}, {cols:4d}), "
            f"max_diff={max_diff:.2e}, row_sum_error={row_sum_error:.2e}"
        )


def benchmark():
    rows, cols = 8192, 1024
    x = torch.randn((rows, cols), device="cuda", dtype=torch.float32)
    output = torch.empty_like(x)

    run_triton = lambda: softmax(x, output)
    run_torch = lambda: torch.softmax(x, dim=1, out=output)

    run_triton()  # compile before timing
    torch.cuda.synchronize()
    triton_ms = triton.testing.do_bench(run_triton, return_mode="median")
    torch_ms = triton.testing.do_bench(run_torch, return_mode="median")
    print(f"\nTriton={triton_ms:.3f} ms, torch.softmax={torch_ms:.3f} ms")


if __name__ == "__main__":
    test_correctness()
    benchmark()

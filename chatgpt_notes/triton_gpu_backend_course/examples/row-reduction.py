import torch

import triton
import triton.language as tl


@triton.jit
def row_sum_kernel(
    x_ptr,
    output_ptr,
    n_cols,
    stride_x_row,
    stride_x_col,
    BLOCK_SIZE: tl.constexpr,
):
    # One Triton program reduces one row to one scalar.
    row = tl.program_id(axis=0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    offsets = row * stride_x_row + cols * stride_x_col
    values = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    row_sum = tl.sum(values, axis=0)
    tl.store(output_ptr + row, row_sum)


def row_sum(x: torch.Tensor):
    assert x.is_cuda and x.ndim == 2
    n_rows, n_cols = x.shape
    output = torch.empty(n_rows, device=x.device, dtype=x.dtype)
    block_size = triton.next_power_of_2(n_cols)

    row_sum_kernel[(n_rows,)](
        x,
        output,
        n_cols,
        x.stride(0),
        x.stride(1),
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
    return output


def test_correctness():
    torch.manual_seed(0)
    for rows, cols in [(1, 1), (4, 127), (257, 513), (128, 1024)]:
        x = torch.randn((rows, cols), device="cuda", dtype=torch.float32)
        actual = row_sum(x)
        expected = torch.sum(x, dim=1)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        max_diff = torch.max(torch.abs(actual - expected)).item()
        print(
            f"shape=({rows:3d}, {cols:4d}), "
            f"block={triton.next_power_of_2(cols):4d}, max_diff={max_diff:.2e}"
        )


def benchmark():
    rows, cols = 4096, 4096
    x = torch.randn((rows, cols), device="cuda", dtype=torch.float32)
    output = torch.empty(rows, device="cuda", dtype=torch.float32)
    block_size = triton.next_power_of_2(cols)

    def run_triton():
        row_sum_kernel[(rows,)](
            x,
            output,
            cols,
            x.stride(0),
            x.stride(1),
            BLOCK_SIZE=block_size,
            num_warps=4,
        )

    run_triton()  # compile before timing
    torch.cuda.synchronize()
    triton_ms = triton.testing.do_bench(run_triton, return_mode="median")
    torch_ms = triton.testing.do_bench(
        lambda: torch.sum(x, dim=1, out=output),
        return_mode="median",
    )
    print(f"\nTriton={triton_ms:.3f} ms, torch.sum={torch_ms:.3f} ms")


if __name__ == "__main__":
    test_correctness()
    benchmark()

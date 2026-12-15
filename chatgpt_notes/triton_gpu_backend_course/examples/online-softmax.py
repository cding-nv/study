import torch

import triton
import triton.language as tl


@triton.jit
def online_softmax_kernel(
    x_ptr,
    output_ptr,
    stride_xm,
    stride_ym,
    n_cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(axis=0)
    cols = tl.arange(0, BLOCK_SIZE)
    row_x = x_ptr + row * stride_xm
    row_output = output_ptr + row * stride_ym

    # Running statistics for the processed prefix of this row.
    running_max = -float("inf")
    running_sum = 0.0

    # First pass: combine one tile at a time using the online-softmax rule.
    for start in range(0, n_cols, BLOCK_SIZE):
        offsets = start + cols
        mask = offsets < n_cols
        values = tl.load(row_x + offsets, mask=mask, other=-float("inf"))
        values = values.to(tl.float32)

        tile_max = tl.max(values, axis=0)
        new_max = tl.maximum(running_max, tile_max)
        running_sum = running_sum * tl.exp(running_max - new_max)
        running_sum += tl.sum(tl.exp(values - new_max), axis=0)
        running_max = new_max

    # A standalone softmax needs a second pass to materialize every output.
    for start in range(0, n_cols, BLOCK_SIZE):
        offsets = start + cols
        mask = offsets < n_cols
        values = tl.load(row_x + offsets, mask=mask, other=-float("inf"))
        probabilities = tl.exp(values.to(tl.float32) - running_max) / running_sum
        tl.store(row_output + offsets, probabilities, mask=mask)


def online_softmax(x: torch.Tensor, block_size: int = 256) -> torch.Tensor:
    assert x.is_cuda and x.ndim == 2
    assert x.dtype == torch.float16
    assert x.stride(1) == 1
    assert block_size == triton.next_power_of_2(block_size)

    n_rows, n_cols = x.shape
    output = torch.empty_like(x)
    online_softmax_kernel[(n_rows,)](
        x,
        output,
        x.stride(0),
        output.stride(0),
        n_cols=n_cols,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
    return output


def test_correctness():
    torch.manual_seed(0)
    for n_rows, n_cols in [(7, 257), (4, 1024), (3, 4351)]:
        x = torch.randn((n_rows, n_cols), device="cuda", dtype=torch.float16)
        actual = online_softmax(x)
        expected = torch.softmax(x, dim=1)

        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-3)
        max_diff = (actual - expected).abs().max().item()
        row_sum_error = (actual.float().sum(dim=1) - 1.0).abs().max().item()
        tiles = triton.cdiv(n_cols, 256)
        print(
            f"rows={n_rows}, cols={n_cols:4d}, tiles={tiles:2d}, "
            f"max_diff={max_diff:.3e}, row_sum_error={row_sum_error:.3e}"
        )


if __name__ == "__main__":
    test_correctness()

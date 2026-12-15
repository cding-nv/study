import torch

import triton
import triton.language as tl


@triton.jit
def add_2d_kernel(
    x_ptr,
    y_ptr,
    output_ptr,
    n_cols,
    stride_x_row,
    stride_x_col,
    stride_y_row,
    stride_y_col,
    stride_output_row,
    stride_output_col,
    BLOCK_SIZE: tl.constexpr,
):
    # One Triton program processes one complete row.
    row = tl.program_id(axis=0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    # Tensor strides are measured in elements, not bytes.
    x_offsets = row * stride_x_row + cols * stride_x_col
    y_offsets = row * stride_y_row + cols * stride_y_col
    output_offsets = row * stride_output_row + cols * stride_output_col

    x = tl.load(x_ptr + x_offsets, mask=mask)
    y = tl.load(y_ptr + y_offsets, mask=mask)
    tl.store(output_ptr + output_offsets, x + y, mask=mask)


def add_2d(x: torch.Tensor, y: torch.Tensor, output: torch.Tensor):
    assert x.is_cuda and y.is_cuda and output.is_cuda
    assert x.ndim == y.ndim == output.ndim == 2
    assert x.shape == y.shape == output.shape

    n_rows, n_cols = x.shape
    block_size = triton.next_power_of_2(n_cols)
    grid = (n_rows,)

    add_2d_kernel[grid](
        x,
        y,
        output,
        n_cols,
        x.stride(0),
        x.stride(1),
        y.stride(0),
        y.stride(1),
        output.stride(0),
        output.stride(1),
        BLOCK_SIZE=block_size,
        num_warps=4,
    )


def check_case(name: str, x: torch.Tensor, y: torch.Tensor, output: torch.Tensor):
    add_2d(x, y, output)
    reference = x + y
    torch.testing.assert_close(output, reference)
    max_diff = torch.max(torch.abs(output - reference)).item()

    print(f"\n{name}")
    print(f"  shape         = {tuple(x.shape)}")
    print(f"  x.stride      = {x.stride()}")
    print(f"  y.stride      = {y.stride()}")
    print(f"  output.stride = {output.stride()}")
    print(f"  max_diff      = {max_diff}")


def test_strides():
    torch.manual_seed(0)
    rows, cols = 257, 513

    # Case 1: standard row-major contiguous tensors.
    x = torch.randn((rows, cols), device="cuda")
    y = torch.randn((rows, cols), device="cuda")
    output = torch.empty((rows, cols), device="cuda")
    check_case("contiguous", x, y, output)

    # Case 2: transpose produces shape [rows, cols] with stride (1, rows).
    x_base = torch.randn((cols, rows), device="cuda")
    y_base = torch.randn((cols, rows), device="cuda")
    output_base = torch.empty((cols, rows), device="cuda")
    check_case(
        "transposed",
        x_base.T,
        y_base.T,
        output_base.T,
    )

    # Case 3: taking every second column produces stride_col=2.
    x_base = torch.randn((rows, cols * 2), device="cuda")
    y_base = torch.randn((rows, cols * 2), device="cuda")
    x_sliced = x_base[:, ::2]
    y_sliced = y_base[:, ::2]
    output = torch.empty((rows, cols), device="cuda")
    check_case("column slice [::2]", x_sliced, y_sliced, output)


if __name__ == "__main__":
    test_strides()

import torch

import triton
import triton.language as tl


@triton.jit
def add_relu_kernel(
    x_ptr,
    y_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    result = tl.maximum(x + y, 0.0)
    tl.store(output_ptr + offsets, result, mask=mask)


def add_relu(
    x: torch.Tensor,
    y: torch.Tensor,
    output: torch.Tensor,
    block_size: int = 512,
    num_warps: int = 4,
):
    assert x.is_cuda and y.is_cuda and output.is_cuda
    assert x.shape == y.shape == output.shape

    n_elements = output.numel()
    grid = (triton.cdiv(n_elements, block_size),)
    add_relu_kernel[grid](
        x,
        y,
        output,
        n_elements,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )


def test_correctness():
    torch.manual_seed(0)
    test_sizes = [1, 255, 256, 257, 4096, 4097, 98432]

    for size in test_sizes:
        # randn provides negative values, so this really tests ReLU.
        x = torch.randn(size, device="cuda")
        y = torch.randn(size, device="cuda")
        output_triton = torch.empty_like(x)

        add_relu(x, y, output_triton)
        output_torch = torch.relu(x + y)
        torch.testing.assert_close(output_triton, output_torch)

        max_diff = torch.max(torch.abs(output_triton - output_torch)).item()
        print(f"size={size:6d}, max_diff={max_diff}")


def benchmark():
    size = 2**24
    x = torch.randn(size, device="cuda")
    y = torch.randn(size, device="cuda")
    triton_output = torch.empty_like(x)
    torch_temp = torch.empty_like(x)

    def run_triton():
        add_relu(x, y, triton_output)

    def run_torch_eager():
        # Two GPU kernels, but no allocation inside the timed region.
        torch.add(x, y, out=torch_temp)
        torch.relu_(torch_temp)

    # Compile Triton and verify both benchmark paths before timing.
    run_triton()
    run_torch_eager()
    torch.cuda.synchronize()
    torch.testing.assert_close(triton_output, torch_temp)

    triton_ms = triton.testing.do_bench(
        run_triton,
        warmup=25,
        rep=100,
        return_mode="median",
    )
    torch_ms = triton.testing.do_bench(
        run_torch_eager,
        warmup=25,
        rep=100,
        return_mode="median",
    )

    element_bytes = x.element_size()
    # Fused: read x, read y, write output = 3 elements.
    fused_bytes = 3 * size * element_bytes
    # Eager add + in-place ReLU: 3 elements + read/write temp = 5 elements.
    eager_bytes = 5 * size * element_bytes
    triton_gbps = fused_bytes / (triton_ms * 1e-3) / 1e9
    torch_gbps = eager_bytes / (torch_ms * 1e-3) / 1e9

    print("\nFused add + ReLU benchmark")
    print(f"Triton fused : {triton_ms:.3f} ms, {triton_gbps:.1f} effective GB/s")
    print(f"PyTorch eager: {torch_ms:.3f} ms, {torch_gbps:.1f} effective GB/s")
    print(f"Speedup      : {torch_ms / triton_ms:.2f}x")
    print("Traffic      : fused=12 bytes/element, eager=20 bytes/element")


if __name__ == "__main__":
    test_correctness()
    benchmark()

import torch

import triton
import triton.language as tl


@triton.jit
def add_kernel(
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
    tl.store(output_ptr + offsets, x + y, mask=mask)


def launch_add(
    x: torch.Tensor,
    y: torch.Tensor,
    output: torch.Tensor,
    block_size: int,
    num_warps: int,
):
    """Launch only the kernel; do not allocate memory here."""
    n_elements = output.numel()
    grid = (triton.cdiv(n_elements, block_size),)
    add_kernel[grid](
        x,
        y,
        output,
        n_elements,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )


def add(
    x: torch.Tensor,
    y: torch.Tensor,
    block_size: int = 1024,
    num_warps: int = 4,
):
    assert x.is_cuda and y.is_cuda
    assert x.shape == y.shape

    output = torch.empty_like(x)
    launch_add(x, y, output, block_size, num_warps)
    return output


def test_num_warps():
    torch.manual_seed(0)
    size = 4096
    block_size = 1024
    wavefront_size = 64

    x = torch.rand(size, device="cuda")
    y = torch.rand(size, device="cuda")
    output_torch = x + y

    for num_warps in [1, 2, 4, 8]:
        output_triton = add(x, y, block_size, num_warps)
        torch.testing.assert_close(output_triton, output_torch)

        max_diff = torch.max(torch.abs(output_torch - output_triton)).item()
        programs = triton.cdiv(size, block_size)
        lanes_per_program = num_warps * wavefront_size
        print(
            f"num_warps={num_warps}, programs={programs}, "
            f"lanes_per_program={lanes_per_program}, max_diff={max_diff}"
        )


def achieved_bandwidth_gbps(n_elements: int, element_size: int, latency_ms: float):
    # Vector add reads x and y once and writes output once: 3 * N elements.
    transferred_bytes = 3 * n_elements * element_size
    return transferred_bytes / (latency_ms * 1e-3) / 1e9


def benchmark():
    # Large enough that launch overhead does not dominate the measurement.
    size = 2**24
    x = torch.rand(size, device="cuda", dtype=torch.float32)
    y = torch.rand(size, device="cuda", dtype=torch.float32)
    output = torch.empty_like(x)

    print("\nTriton benchmark (lower ms and higher GB/s are better)")
    print("block  warps  programs     ms      GB/s")

    for block_size in [256, 512, 1024, 2048]:
        for num_warps in [1, 2, 4, 8]:
            # Avoid assigning more hardware lanes than logical elements.
            if num_warps * 64 > block_size:
                continue

            # Compile before timing. output is allocated outside the timed function.
            launch_add(x, y, output, block_size, num_warps)
            torch.cuda.synchronize()

            latency_ms = triton.testing.do_bench(
                lambda: launch_add(x, y, output, block_size, num_warps),
                warmup=25,
                rep=100,
                return_mode="median",
            )
            gbps = achieved_bandwidth_gbps(size, x.element_size(), latency_ms)
            programs = triton.cdiv(size, block_size)
            print(
                f"{block_size:5d}  {num_warps:5d}  {programs:8d}  "
                f"{latency_ms:7.3f}  {gbps:8.1f}"
            )

    # torch.add with a preallocated output is a fairer baseline than x + y,
    # because x + y would allocate memory inside the timed region.
    torch_ms = triton.testing.do_bench(
        lambda: torch.add(x, y, out=output),
        warmup=25,
        rep=100,
        return_mode="median",
    )
    torch_gbps = achieved_bandwidth_gbps(size, x.element_size(), torch_ms)
    print(f"torch.add                         {torch_ms:7.3f}  {torch_gbps:8.1f}")


if __name__ == "__main__":
    test_num_warps()
    benchmark()

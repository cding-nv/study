import math

import torch

import triton
import triton.language as tl


@triton.jit
def attention_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    output_ptr,
    M,
    N: tl.constexpr,
    sm_scale: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    # One program computes BLOCK_M query rows for one head.
    block_m = tl.program_id(axis=0)
    offs_m = block_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    q_offsets = offs_m[:, None] * BLOCK_D + offs_d[None, :]
    q = tl.load(q_ptr + q_offsets, mask=offs_m[:, None] < M, other=0.0)

    # Online-softmax state for each query row.
    running_max = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    running_sum = tl.zeros((BLOCK_M,), tl.float32)
    accumulator = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)

    for start_n in range(0, N, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        valid_n = offs_n < N

        k_offsets = offs_n[:, None] * BLOCK_D + offs_d[None, :]
        k = tl.load(k_ptr + k_offsets, mask=valid_n[:, None], other=0.0)
        scores = tl.dot(q, tl.trans(k)) * sm_scale
        score_mask = valid_n[None, :]
        if CAUSAL:
            score_mask = score_mask & (offs_n[None, :] <= offs_m[:, None])
        scores = tl.where(score_mask, scores, -float("inf"))

        tile_max = tl.max(scores, axis=1)
        new_max = tl.maximum(running_max, tile_max)
        alpha = tl.exp(running_max - new_max)
        probabilities = tl.exp(scores - new_max[:, None])

        # Rescale both old online-softmax state variables to the new maximum.
        running_sum = running_sum * alpha + tl.sum(probabilities, axis=1)
        accumulator *= alpha[:, None]

        v_offsets = offs_n[:, None] * BLOCK_D + offs_d[None, :]
        v = tl.load(v_ptr + v_offsets, mask=valid_n[:, None], other=0.0)
        accumulator += tl.dot(probabilities.to(tl.float16), v)
        running_max = new_max

    output = accumulator / running_sum[:, None]
    output_offsets = offs_m[:, None] * BLOCK_D + offs_d[None, :]
    tl.store(output_ptr + output_offsets, output, mask=offs_m[:, None] < M)


def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_m: int = 16,
    block_n: int = 16,
    num_warps: int = 4,
    causal: bool = False,
) -> torch.Tensor:
    assert q.is_cuda and k.is_cuda and v.is_cuda
    assert q.dtype == k.dtype == v.dtype == torch.float16
    assert q.ndim == k.ndim == v.ndim == 2
    assert q.shape[1] == k.shape[1] == v.shape[1] == 64
    assert k.shape[0] == v.shape[0]
    assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
    assert block_m in (16, 32, 64)
    assert block_n in (16, 32, 64)
    assert num_warps in (4, 8)

    M, head_dim = q.shape
    N = k.shape[0]
    if causal:
        assert M == N, "the teaching causal kernel expects self-attention"
    output = torch.empty_like(q)
    grid = (triton.cdiv(M, block_m),)

    attention_kernel[grid](
        q,
        k,
        v,
        output,
        M,
        N=N,
        sm_scale=1.0 / math.sqrt(head_dim),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=head_dim,
        CAUSAL=causal,
        num_warps=num_warps,
    )
    return output


def torch_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
) -> torch.Tensor:
    scale = 1.0 / math.sqrt(q.shape[1])
    scores = torch.matmul(q.float(), k.float().transpose(0, 1)) * scale
    if causal:
        causal_mask = torch.triu(
            torch.ones_like(scores, dtype=torch.bool), diagonal=1
        )
        scores = scores.masked_fill(causal_mask, -float("inf"))
    return torch.matmul(torch.softmax(scores, dim=1), v.float()).to(q.dtype)


def test_correctness():
    torch.manual_seed(0)
    for M, N in [(17, 33), (32, 64), (65, 97)]:
        q = torch.randn((M, 64), device="cuda", dtype=torch.float16)
        k = torch.randn((N, 64), device="cuda", dtype=torch.float16)
        v = torch.randn((N, 64), device="cuda", dtype=torch.float16)

        actual = attention(q, k, v)
        expected = torch_attention(q, k, v)
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
        max_diff = (actual - expected).abs().max().item()
        print(
            f"M={M:2d}, N={N:2d}, head_dim=64, "
            f"kv_tiles={triton.cdiv(N, 16):2d}, max_diff={max_diff:.3e}"
        )

    for seq_len in (33, 64, 97):
        q = torch.randn((seq_len, 64), device="cuda", dtype=torch.float16)
        k = torch.randn((seq_len, 64), device="cuda", dtype=torch.float16)
        v = torch.randn((seq_len, 64), device="cuda", dtype=torch.float16)

        actual = attention(q, k, v, block_n=32, causal=True)
        expected = torch_attention(q, k, v, causal=True)
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
        max_diff = (actual - expected).abs().max().item()
        print(
            f"causal seq={seq_len:2d}, kv_tiles={triton.cdiv(seq_len, 32):2d}, "
            f"max_diff={max_diff:.3e}"
        )


if __name__ == "__main__":
    test_correctness()

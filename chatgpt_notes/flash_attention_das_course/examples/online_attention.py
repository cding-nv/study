"""Standard-library teaching reference; validates algebra, not GPU performance.

Run: python3 examples/online_attention.py
Inputs: finite Q/K/V, single head, no dropout/bias; explicit boolean mask.
Fully masked rows use output=0 and LSE=-inf in this reference.
"""

import math
import random


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def dense_attention(q, k, v, mask):
    scale = 1.0 / math.sqrt(len(q[0]))
    output, lse = [], []
    for i, qi in enumerate(q):
        ids = [j for j in range(len(k)) if mask[i][j]]
        if not ids:
            output.append([0.0] * len(v[0]))
            lse.append(-math.inf)
            continue
        scores = [dot(qi, k[j]) * scale for j in ids]
        maximum = max(scores)
        weights = [math.exp(s - maximum) for s in scores]
        denominator = sum(weights)
        output.append([
            sum(w * v[j][d] for w, j in zip(weights, ids)) / denominator
            for d in range(len(v[0]))
        ])
        lse.append(maximum + math.log(denominator))
    return output, lse


def online_attention(q, k, v, mask, block_size, reverse=False, trace=False):
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    scale = 1.0 / math.sqrt(len(q[0]))
    starts = list(range(0, len(k), block_size))
    if reverse:
        starts.reverse()
    output, lse = [], []
    for i, qi in enumerate(q):
        maximum, denominator = -math.inf, 0.0
        numerator = [0.0] * len(v[0])
        for start in starts:
            ids = [j for j in range(start, min(start + block_size, len(k)))
                   if mask[i][j]]
            # Skipping an empty tile avoids exp(-inf - -inf).
            if not ids:
                continue
            scores = [dot(qi, k[j]) * scale for j in ids]
            new_maximum = max(maximum, max(scores))
            alpha = math.exp(maximum - new_maximum)
            weights = [math.exp(s - new_maximum) for s in scores]
            denominator = alpha * denominator + sum(weights)
            numerator = [
                alpha * old + sum(w * v[j][d] for w, j in zip(weights, ids))
                for d, old in enumerate(numerator)
            ]
            maximum = new_maximum
            if trace:
                print(f"row={i} keys={ids} m={maximum:.10f} "
                      f"alpha={alpha:.10f} l={denominator:.10f} u={numerator}")
        output.append([x / denominator for x in numerator]
                      if denominator else [0.0] * len(numerator))
        lse.append(maximum + math.log(denominator)
                   if denominator else -math.inf)
    return output, lse


def check(actual, expected):
    out, lse = actual
    ref_out, ref_lse = expected
    error = 0.0
    for got_row, want_row in zip(out, ref_out):
        for got, want in zip(got_row, want_row):
            assert math.isclose(got, want, rel_tol=1e-11, abs_tol=1e-11), (got, want)
            error = max(error, abs(got - want))
    for got, want in zip(lse, ref_lse):
        assert got == want or math.isclose(got, want, rel_tol=1e-11, abs_tol=1e-11)
    return error


def main():
    q = [[1.0]]
    k = [[math.log(x)] for x in (1, 2, 4, 8)]
    v = [[float(x)] for x in (10, 20, 30, 40)]
    mask = [[True] * 4]
    result = online_attention(q, k, v, mask, 2, trace=True)
    check(result, dense_attention(q, k, v, mask))
    assert math.isclose(result[0][0][0], 490.0 / 15.0)
    print(f"hand example output={result[0][0][0]:.10f}")

    rng = random.Random(42)
    cases = []
    for nq, nk, causal in ((7, 11, False), (9, 9, True),
                           (3, 11, True), (11, 3, True)):
        q = [[rng.uniform(-2, 2) for _ in range(5)] for _ in range(nq)]
        k = [[rng.uniform(-2, 2) for _ in range(5)] for _ in range(nk)]
        v = [[rng.uniform(-2, 2) for _ in range(3)] for _ in range(nk)]
        mask = [[not causal or j <= i + nk - nq for j in range(nk)]
                for i in range(nq)]
        cases.append((q, k, v, mask))
    cases.append(([[1.0]], [[1000.0], [1001.0], [-1000.0]],
                  [[1.0], [3.0], [9.0]], [[True] * 3]))
    cases.append(([[1.0]], [[1.0], [2.0]], [[7.0], [9.0]], [[False] * 2]))
    cases.append(([[1.0]], [[1.0], [2.0], [3.0], [4.0]],
                  [[7.0], [9.0], [11.0], [13.0]], [[False, False, True, False]]))
    count, max_error = 0, 0.0
    for q, k, v, mask in cases:
        reference = dense_attention(q, k, v, mask)
        for block_size in (1, 2, 4, 64):
            for reverse in (False, True):
                max_error = max(max_error, check(
                    online_attention(q, k, v, mask, block_size, reverse), reference))
                count += 1
    print(f"PASS: {count} comparisons; max output absolute error={max_error:.3e}")
    print("This verifies CPU reference algebra, not a production GPU kernel.")


if __name__ == "__main__":
    main()

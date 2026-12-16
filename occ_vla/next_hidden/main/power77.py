"""PREREG (77): power of the two main tests before any run (draft "検出力"). Paired McNemar mid-p, two-sided, on 60 states,
20,000 simulated runs (random.Random(0)), counted as a win only when the test is significant in the predicted direction.
Reported at alpha 0.025 (Holm's first step, conservative) and 0.05. Standard library only.
  python3 main/power77.py"""
import math, random

def midp(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    cdf = sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n; pmf = math.comb(n, k) / 2 ** n
    return min(1.0, 2 * (cdf - 0.5 * pmf))

rng = random.Random(0); N, R = 60, 20000
for name, b, c in [("main 1, (69) G2 pattern: QWEN only 27, BLIND only 1", 27, 1),
                   ("main 1, (57) add. 1 pattern: 16 vs 4", 16, 4),
                   ("main 2, guide: 15 vs 0 (half the microwave guesses wrong, all rescued)", 15, 0)]:
    w25 = w50 = 0
    for _ in range(R):
        x = y = 0
        for _ in range(N):
            u = rng.random()
            if u < b / N: x += 1
            elif u < (b + c) / N: y += 1
        p = midp(x, y)
        if x > y:
            w25 += p < 0.025; w50 += p < 0.05
    print(f"{name}: power alpha 0.025 = {w25 / R:.3f}, alpha 0.05 = {w50 / R:.3f}")

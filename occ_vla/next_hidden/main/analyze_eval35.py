"""PREREG (35) stage 4 analysis (pure python): paired success base vs ft on the 50 eval states, McNemar exact two-sided
(binomial on discordant pairs), Clopper-Pearson 95% CI for each success rate, and the descriptive counts.
  python3 main/analyze_eval35.py [--tag eval35]"""
import argparse, json, math, pathlib

HERE = pathlib.Path(__file__).resolve().parents[1]


def binom_cdf(k, n, p=0.5):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(0, k + 1))


def mcnemar_exact(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * binom_cdf(min(b, c), n))


def beta_ppf(q, a, b):   # bisection on the regularised incomplete beta via a series (adequate for n <= 50)
    def I(x):
        if x <= 0: return 0.0
        if x >= 1: return 1.0
        n = a + b - 1   # integer a, b: I_x(a, b) = P(Bin(n, x) >= a)
        return sum(math.comb(int(n), j) * x ** j * (1 - x) ** (int(n) - j) for j in range(int(a), int(n) + 1))
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if I(mid) < q else (lo, mid)
    return (lo + hi) / 2


def clopper_pearson(k, n, alpha=0.05):
    lo = 0.0 if k == 0 else beta_ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta_ppf(1 - alpha / 2, k + 1, n - k)
    return lo, hi


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="eval35"); ap.add_argument("--n", type=int, default=50)
    a = ap.parse_args()
    R = {c: {int(p.stem[2:]): json.load(open(p)) for p in (HERE / "main" / "runs" / f"{c}_{a.tag}").glob("ep*.json")}
         for c in ["BASE", "FT"]}
    idx = sorted(set(R["BASE"]) & set(R["FT"]))
    out = dict(tag=a.tag, n_paired=len(idx), n_base=len(R["BASE"]), n_ft=len(R["FT"]))
    for c in ["BASE", "FT"]:
        rs = [R[c][i] for i in idx]; k = sum(r["success"] for r in rs)
        succ_steps = [r["steps"] for r in rs if r["success"]]
        out[c] = dict(success=k, rate=k / len(rs) if rs else None, ci95_clopper_pearson=[round(x, 4) for x in clopper_pearson(k, len(rs))],
                      opened_ever=sum(r["opened_ever"] for r in rs), mug_out_ever=sum(r["mug_out_ever"] for r in rs),
                      bystander_moved_any=sum(r["bystander_moved_any"] for r in rs),
                      steps_success_mean=round(sum(succ_steps) / len(succ_steps), 1) if succ_steps else None,
                      steps_all_mean=round(sum(r["steps"] for r in rs) / len(rs), 1),
                      seed_check=[r["seed"] for r in rs][:3])
    assert all(R["BASE"][i]["seed"] == R["FT"][i]["seed"] for i in idx)
    b = sum(R["BASE"][i]["success"] and not R["FT"][i]["success"] for i in idx)
    c = sum(R["FT"][i]["success"] and not R["BASE"][i]["success"] for i in idx)
    out["discordant"] = dict(base_only=b, ft_only=c, both=sum(R["BASE"][i]["success"] and R["FT"][i]["success"] for i in idx),
                             neither=sum(not R["BASE"][i]["success"] and not R["FT"][i]["success"] for i in idx))
    out["mcnemar_exact_two_sided_p"] = mcnemar_exact(b, c)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

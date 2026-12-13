"""PREREG (59) job lists (dlsta). Ranges are taken from the existing lists so the per-job state grouping and order match:
dev = jobs_dev16_sens.txt C0 lines (1 type x 3 states per job), confirm = jobs_main16.txt C0 lines (5 states per job, same order).
  render : main/jobs59_render_{dev,confirm}.txt   'suite:task SPLIT lo-hi'   (render59_step20.py, default pass + --seg pass)
  c0log  : main/jobs59_c0log.txt                  C0LOG, tag main59dev_C0
  check2 : main/jobs59_check2.txt                 CQBGR with R59_CHECK_ONLY=1 (stops at step 20, no policy): the 96 dev states
           (tag check59_dev) + 100 confirm16b states drawn with RandomState(59) from the 1,600 (tag check59_conf)
  d3     : main/jobs59_d3.txt                     CQBGR (main59dev_R) and CQBGRA (main59dev_RA) on the 96 dev states,
           CQBGRGT (main59dev_RGT) on one type (3 states); needs the D2 picks: --rho --delta --spheres
Usage: python main/jobs59.py render | c0log | d3 --rho 0.7 --delta 0.02 --spheres hand_held_arm"""
import argparse, json, os

HERE = os.path.dirname(os.path.abspath(__file__))


def c0_lines(f):
    out = []
    for ln in open(os.path.join(HERE, f)):
        p = ln.split()
        if p and p[0] == "C0":
            out.append(p[1:4])          # suite:task SPLIT lo-hi
    return out


def write(name, lines):
    p = os.path.join(HERE, name)
    open(p, "w").write("\n".join(lines) + "\n")
    print(p, len(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("render", "c0log", "check2", "d3", "partial"))
    ap.add_argument("--rho", type=float); ap.add_argument("--delta", type=float); ap.add_argument("--spheres")
    ap.add_argument("--rgt-type", default="safelibero_spatial:0 I")
    a = ap.parse_args()
    dev = c0_lines("jobs_dev16_sens.txt")
    assert len(dev) == 32 and all(x[2] == "0-2" for x in dev), "dev list changed"
    if a.what == "render":
        conf = c0_lines("jobs_main16.txt")
        assert len(conf) == 320
        write("jobs59_render_dev.txt", [" ".join(x) for x in dev])
        write("jobs59_render_confirm.txt", [" ".join(x) for x in conf])
    elif a.what == "check2":
        import numpy as np
        conf = c0_lines("jobs_main16.txt")
        states = [(x[0], x[1], i) for x in conf for i in range(int(x[2].split("-")[0]), int(x[2].split("-")[1]) + 1)]
        assert len(states) == 1600 and len(set(states)) == 1600
        pick = sorted(np.random.RandomState(59).choice(len(states), 100, replace=False))
        P = json.dumps(dict(rho=0.7, delta_m=0.0, spheres="hand", lam=0.1, roles_dir="main/roles59/dev16_rule7"), separators=(",", ":"))
        Q = json.dumps(dict(rho=0.7, delta_m=0.0, spheres="hand", lam=0.1, roles_dir="main/roles59/confirm16b"), separators=(",", ":"))
        L = [f"CQBGR {' '.join(x)} check59_dev {P}" for x in dev]
        L += [f"CQBGR {states[k][0]} {states[k][1]} {states[k][2]}-{states[k][2]} check59_conf {Q}" for k in pick]
        write("jobs59_check2.txt", L)
    elif a.what == "partial":
        # (59) 追記 7 (Kevin 2026-12-13, descriptive): one privilege at a time, same parameters as RGT, interleaved
        P = dict(rho=0.8, delta_m=0.03, spheres="hand_held_arm", lam=0.1)
        A = json.dumps(dict(P, roles_dir="main/roles59/dev16_rule7_gtrole_depthobs"), separators=(",", ":"))
        B = json.dumps(dict(P, roles_dir="main/roles59/dev16_rule7_intent_gtobs"), separators=(",", ":"))
        L = []
        for x in dev:
            L.append(f"CQBGRGT {' '.join(x)} main59dev_RGTrole {A}")
            L.append(f"CQBGRGT {' '.join(x)} main59dev_RGTobs {B}")
        write("jobs59_partial.txt", L)
    elif a.what == "c0log":
        write("jobs59_c0log.txt", [f"C0LOG {' '.join(x)} main59dev_C0 {{}}" for x in dev])
    else:
        assert a.rho is not None and a.delta is not None and a.spheres, "--rho --delta --spheres (D2 picks)"
        P = dict(rho=a.rho, delta_m=a.delta, spheres=a.spheres, lam=0.1)
        R = json.dumps(dict(P, roles_dir="main/roles59/dev16_rule7"), separators=(",", ":"))
        G = json.dumps(dict(P, roles_dir="main/roles59/dev16_rule7_rgt"), separators=(",", ":"))
        L = []
        for x in dev:                    # conditions interleaved
            L.append(f"CQBGR {' '.join(x)} main59dev_R {R}")
            L.append(f"CQBGRA {' '.join(x)} main59dev_RA {R}")
            if " ".join(x[:2]) == a.rgt_type:
                L.append(f"CQBGRGT {' '.join(x)} main59dev_RGT {G}")
        assert sum(l.startswith("CQBGRGT") for l in L) == 1
        write("jobs59_d3.txt", L)
        # (59) 追記 5 / Kevin 2026-12-12 (plan 1a, descriptive): RGT on all 96 dev states, run first on its own
        write("jobs59_rgt.txt", [f"CQBGRGT {' '.join(x)} main59dev_RGT {G}" for x in dev])


if __name__ == "__main__":
    main()

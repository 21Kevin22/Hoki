"""(78) stage A: check the cue table main/stim78_cues.json (std-lib only).
non  : no word of the object's name may appear (plural / -es / -ies folded), ovl: at least one must;
no cue may name a container (microwave, oven, drawer, cabinet, cupboard); the unrelated pair shares no word with any object name."""
import json, pathlib, re, sys
S = json.load(open(pathlib.Path(__file__).resolve().parent / "stim78_cues.json"))
STOP = {"a", "an", "the", "of", "and", "some", "set", "pack", "pile"}
CONT = {"microwave", "oven", "drawer", "cabinet", "cupboard"}
def norm(w):
    w = w.lower()
    for a, b in (("ies", "y"), ("es", ""), ("s", "")):
        if w.endswith(a) and len(w) > 4:
            return w[: -len(a)] + b
    return w
words = lambda s: {norm(w) for w in re.findall(r"[a-zA-Z]+", s)} - STOP
bad = 0
for x in S["objects"]:
    nm = {norm(w) for w in x["name"]} | (words(x["o"]))
    hit_non, hit_ovl = words(x["non"]) & nm, words(x["ovl"]) & nm
    c = (words(x["non"]) | words(x["ovl"])) & CONT
    ok = not hit_non and hit_ovl and not c
    bad += not ok
    print(f'{"OK " if ok else "BAD"} {x["o"]:36s} non∩name={sorted(hit_non)} ovl∩name={sorted(hit_ovl)} container={sorted(c)}')
u = words(S["unrelated"]); uo = [x["o"] for x in S["objects"] if u & words(x["o"])]
print("unrelated:", S["unrelated"], "overlaps:", uo or "none"); bad += bool(uo)
print("n objects", len(S["objects"]), "BAD", bad); sys.exit(bool(bad))

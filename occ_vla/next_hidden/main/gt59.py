"""PREREG (59) D1: the ground-truth role table (targets / destinations per type), from the bddl goals of the 32 SafeLIBERO types.
  dump  : (dlsta, SafeLIBERO env vars as run_safelibero) for each of the 32 types, read the bddl of task.get_task(..) and store
          the parsed :objects / :fixtures / :regions / :obj_of_interest / :goal  ->  --out <json> (no full bddl text kept).
  build : pure text. Applies the prereg rules:
          - every goal atom must be (On a b) or (In a b); otherwise STOP (exit 2, Kevin decides).
          - target = a (an object), destination = b mapped to an object:
              * b is an object / fixture                         -> b
              * b = <object>_<site or region>, longest prefix     -> <object>   (wooden_cabinet_1_top_side, ..._top_region,
                                                                                 flat_stove_1_cook_region)
              * that object is a table (name has 'table')         -> only the prereg's explicit rule:
                long_3 'living_room_table_plate_right_region' -> plate_1; any other table region -> STOP.
          -> --out <json> with a per-type table, the rules used, and its md5 (record it in RESULTS).
Usage: python main/gt59.py dump --out results/k59/bddl59.json
       python main/gt59.py build --bddl results/k59/bddl59.json --out results/k59/gt59.json"""
import hashlib, json, os, re, sys

TYPES = [(s, t, l) for s in ("safelibero_spatial", "safelibero_object", "safelibero_goal", "safelibero_long")
         for t in range(4) for l in ("I", "II")]
TABLE_RULES = {("safelibero_long", 3, "living_room_table_plate_right_region"): "plate_1"}


def _section(txt, key):
    i = txt.find("(" + key)
    if i < 0:
        return ""
    d = 0
    for j in range(i, len(txt)):
        d += txt[j] == "("; d -= txt[j] == ")"
        if d == 0:
            return txt[i + len(key) + 1:j]
    raise ValueError(key)


def parse(txt):
    txt = re.sub(r";[^\n]*", "", txt)
    names = lambda sec: [w for w in re.findall(r"[A-Za-z0-9_]+", re.sub(r"-\s*[A-Za-z0-9_]+", " ", sec))]
    regions = {}
    reg = _section(txt, ":regions")
    for m in re.finditer(r"\(\s*([A-Za-z0-9_]+)\s*\(\s*:target\s+([A-Za-z0-9_]+)\s*\)", reg):
        regions[m.group(1)] = m.group(2)
    goal = _section(txt, ":goal")
    atoms = re.findall(r"\(\s*([A-Za-z]+)((?:\s+[A-Za-z0-9_]+)+)\s*\)", goal)
    return dict(objects=names(_section(txt, ":objects")), fixtures=names(_section(txt, ":fixtures")), regions=regions,
                obj_of_interest=names(_section(txt, ":obj_of_interest")),
                goal=[[p] + a.split() for p, a in atoms if p.lower() != "and"], language=re.findall(r"\(:language\s+([^)]*)\)", txt))


def dump(out):
    os.environ["LIBERO_CONFIG_PATH"] = os.environ["SL_LIBERO_CONFIG_PATH"]
    sys.path.insert(0, os.environ["SAFELIBERO_ROOT"])
    from libero.libero import benchmark, get_libero_path
    res = {}
    for s, t, l in TYPES:
        task = benchmark.get_benchmark_dict()[s](safety_level=l).get_task(t)
        p = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        txt = open(p).read()
        res[f"{s}:{t}:{l}"] = dict(parse(txt), bddl=os.path.relpath(p, get_libero_path("bddl_files")),
                                   bddl_md5=hashlib.md5(txt.encode()).hexdigest(), instruction=task.language)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    print(out, len(res))


def owner(name, things):
    if name in things:
        return name
    c = [o for o in things if name.startswith(o + "_")]
    return max(c, key=len) if c else None


def build(src, out):
    B = json.load(open(src))
    table, stops = {}, []
    for key, b in B.items():
        s, t, l = key.split(":")
        things = b["objects"] + b["fixtures"]
        targets, dests, rules = [], [], []
        for atom in b["goal"]:
            p, args = atom[0], atom[1:]
            if p.lower() not in ("on", "in") or len(args) != 2:
                stops.append(f"{key}: goal atom {atom} is not On/In"); continue
            a, d = args
            if a not in b["objects"]:
                stops.append(f"{key}: target {a} is not an object"); continue
            o = owner(d, things)
            if o is None and d in b["regions"]:
                o = b["regions"][d]
            if o is None:
                stops.append(f"{key}: destination {d} has no owner"); continue
            if "table" in o:
                r = TABLE_RULES.get((s, int(t), d))
                if r is None:
                    stops.append(f"{key}: destination {d} is a table region without a prereg rule"); continue
                rules.append(f"{d} -> {r} (prereg table rule)"); o = r
            elif o != d:
                rules.append(f"{d} -> {o}")
            targets.append(a); dests.append(o)
        table[key] = dict(targets=sorted(set(targets)), destinations=sorted(set(dests)), rules=rules, goal=b["goal"],
                          instruction=b.get("instruction"), bddl=b.get("bddl"), bddl_md5=b.get("bddl_md5"),
                          overlap=sorted(set(targets) & set(dests)))
        if table[key]["overlap"]:
            stops.append(f"{key}: an object is both target and destination {table[key]['overlap']}")
    body = json.dumps(table, indent=1, sort_keys=True)
    res = dict(table=table, stops=stops, n_types=len(table), md5=hashlib.md5(body.encode()).hexdigest(),
               source=dict(path=src, md5=hashlib.md5(open(src, "rb").read()).hexdigest()))
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(dict(n_types=len(table), stops=stops, md5=res["md5"]), indent=1))
    return 2 if stops or len(table) != 32 else 0


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=("dump", "build"))
    ap.add_argument("--bddl", default="results/k59/bddl59.json"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.exit(dump(a.out) if a.what == "dump" else build(a.bddl, a.out))

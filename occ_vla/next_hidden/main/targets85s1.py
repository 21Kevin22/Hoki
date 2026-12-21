"""PREREG (85) suppl. 1: objects of an instruction whose parsed target list is empty (plan (1) only).
Order: parse_instruction targets -> (84) suppl. 1 'take the P out' -> this rule (only when both give nothing).
This rule: split the instruction at ' and '; in each clause, a leading verb (push / turn on / turn off / open / close /
put / place / pick up), then the object phrase, which ends at ' to ', ' on ', ' in ', ' into ', ' onto ', ' of ' or the
clause end. Leading 'the' / 'both' are dropped; 'it' is skipped. Each phrase -> classes by roles71.to_class's ranking
without its last tie-break (shorter class name): every class tied with the best on (last word, shared words, extra
label words) is an alternative, and the phrase counts as visible if any alternative is detected (>= 0.25).
No shared word -> no class -> counts as visible (as before)."""
import os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate84_det as G84
import roles71 as R

VERB = re.compile(r"^(?:push|turn on|turn off|open|close|put|place|pick up)\s+(?:(?:the|both)\s+)*(.+?)"
                  r"(?:\s+(?:to|on|in|into|onto|of)\s+.*)?$")


def alternatives(phrase, classes):
    w = R.words(R.head(phrase))
    if not w:
        return []
    lab = lambda c: R.words(R.LABELS.get(c, c.replace("_", " ")))
    key = lambda c: (lab(c)[-1:] == w[-1:], len(set(w) & set(lab(c))), -len(set(lab(c)) - set(w)))
    best = max(key(c) for c in classes)
    if best[1] == 0:
        return []
    return sorted(c for c in classes if key(c) == best)


def clause_objects(instr):
    out = []
    for cl in instr.lower().strip().rstrip(".").split(" and "):
        m = VERB.match(cl.strip())
        if m and m.group(1) != "it":
            out.append(m.group(1))
    return out


def targets_s1(ent, instr, classes):
    """list of dict(phrase, alts): alts = [] -> no class (visible); one target is visible if any alt is detected."""
    tg = G84.targets_for_plan(ent, instr, classes)
    if tg:
        return [dict(phrase=e["phrase"], alts=[e["cls"]] if e["cls"] else []) for e in tg]
    return [dict(phrase=p, alts=alternatives(p, classes)) for p in clause_objects(instr)]

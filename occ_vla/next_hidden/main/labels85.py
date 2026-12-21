"""PREREG (85) §2.2 label table for one detector's classes (before any scoring; training data only).
  python main/labels85.py <data85.json> <(73) class_labels.json> <out class_labels.json>
Rule: a (73) class keeps its (73) label; a merged base class gets the label without size words (MERGED below);
a new class gets its name with '_' -> ' ' and a leading 'akita ' dropped. Prints label collisions (same last word)."""
import collections, json, re, sys
MERGED = {"wine_bottle": "wine bottle", "moka_pot": "moka pot", "milk": "milk", "red_coffee_mug": "red mug",
          "white_storage_box": "white storage box", "yellow_book": "book"}
d, l73, out = sys.argv[1:4]
classes = json.load(open(d))["classes"]; L73 = json.load(open(l73))
lab = {}
for c in classes:
    lab[c] = L73[c] if c in L73 else MERGED.get(c) or re.sub(r"^akita ", "", c.replace("_", " "))
json.dump(lab, open(out, "w"), indent=1)
last = collections.defaultdict(list)
for c, v in lab.items():
    last[v.split()[-1]].append(c)
print(json.dumps(dict(n=len(lab), new=[c for c in classes if c not in L73], shared_last_word={k: v for k, v in last.items() if len(v) > 1})))

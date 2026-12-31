from locations import RUN
from pathlib import Path
import csv, json, torch
from collections import Counter

root = RUN
index = torch.load(root / "index.pt", weights_only=True)
names = index["classes"]
n = index["n"]
val = index["paths"][n:]
stems = {str(Path(p).with_suffix("")) for p in index["paths"]}


def group(p):
    s = str(Path(p).with_suffix(""))
    while True:
        parent, _, suffix = s.rpartition("_")
        if not suffix.isdecimal() or parent not in stems:
            return s
        s = parent


dup = {int(i) for i in (root / "duplicates.txt").read_text().splitlines()}
blocked = {group(val[i]) for i in dup}
keep = [i for i, p in enumerate(val) if group(p) not in blocked]
print("filtered", len(val) - len(keep), "remaining", len(keep))
torch.save(keep, root / "keep.pt")
if not (root / "best.pth").exists():
    quit()
checkpoint = torch.load(root / "best.pth", map_location="cpu", weights_only=True)
with open(root / "errors.csv", encoding="utf-8-sig") as f:
    errors = {r["file"]: r["predicted"] for r in csv.DictReader(f)}
assert len(val) - len(errors) == checkpoint["correct"]
labels = index["labels"][n:].tolist()


def score(ids):
    total = Counter()
    misses = Counter()
    pairs = Counter()
    for i in ids:
        label = names[labels[i]]
        total[label] += 1
        if val[i] in errors:
            misses[label] += 1
            pairs[label, errors[val[i]]] += 1
    correct = len(ids) - sum(misses.values())
    print(checkpoint["epoch"], correct, len(ids), correct / len(ids))
    return total, misses, pairs


score(range(len(val)))
score([i for i in range(len(val)) if i not in dup])
total, misses, pairs = score(keep)
print("macro recall", sum(1 - misses[c] / total[c] for c in names) / len(names))
print("confusions", pairs.most_common(8))
with open(root / "filtered_classes.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["class", "correct", "count", "recall"])
    for c in sorted(names, key=lambda c: -misses[c] / total[c]):
        w.writerow([c, total[c] - misses[c], total[c], 1 - misses[c] / total[c]])
# Score only one source image per surviving group where possible.
sources = [i for i in keep if group(val[i]) == str(Path(val[i]).with_suffix(""))]
print("source files by naming convention")
score(sources)
with open(root / "filtered_errors.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["file", "actual", "predicted"])
    for i in keep:
        if val[i] in errors:
            w.writerow([val[i], names[labels[i]], errors[val[i]]])
summary = {
    "epoch": checkpoint["epoch"],
    "total": len(val),
    "correct": len(val) - len(errors),
    "identical_to_train": len(dup),
    "filtered_total": len(keep),
    "filtered_correct": len(keep) - sum(misses.values()),
    "macro_recall": sum(1 - misses[c] / total[c] for c in names) / len(names),
    "source_total": len(sources),
    "source_correct": sum(val[i] not in errors for i in sources),
}
(root / "summary.json").write_text(json.dumps(summary, indent=2))

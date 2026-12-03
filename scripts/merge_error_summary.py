"""Deep-merge several JSON summaries into one (later files win on conflicts).
Usage: python scripts/merge_error_summary.py OUT.json IN1.json IN2.json ...
Dicts are merged key by key, so entries from every input are kept."""
import json, sys

def merge(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        out = dict(a)
        for k, v in b.items():
            out[k] = merge(a[k], v) if k in a else v
        return out
    return b

if len(sys.argv) < 3:
    sys.exit(__doc__)
out, ins = sys.argv[1], sys.argv[2:]
merged = {}
for p in ins:
    with open(p, encoding="utf-8-sig") as f:      # utf-8-sig also reads files with a BOM
        merged = merge(merged, json.load(f))
with open(out, "w", encoding="utf-8") as f:
    json.dump(merged, f, indent=2)
print("merged", len(ins), "files ->", out)

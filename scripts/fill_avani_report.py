"""Fill reports/avani_results_template.md -> reports/avani_results.md with REAL numbers from the repo.

Run from the repo root (venv active):
    python scripts/run_truncation_ablation.py | Tee-Object results/metrics/truncation_ablation_log.txt
    python scripts/make_noise_review_sheet.py      # then have 2 people fill the sheet
    python scripts/fill_avani_report.py

Reads : results/predictions/*.npz (LoRA, tuned MiniLM; DeBERTa if a validation .npz exists),
        data/raw/train.csv (label-conflict audit), results/metrics/truncation_ablation_log.txt,
        results/metrics/noise_review_sheet.csv + noise_review_key.csv.
Writes: reports/avani_results.md   (and prints every number it used, plus any placeholder left).
Nothing is estimated: if an input is missing the placeholder stays and a clear message is printed."""
import json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiment import load_predictions  # noqa: E402  (ids, p, y) as used by run_error_analysis.py

PRIOR_LL, HGB_LL, LEN_ONLY_LL = 1.097224, 1.015843, 1.077582    # from the report's own §1/§2
PRED = ROOT / "results/predictions"
GROUPS = [
    ("LoRA Qwen2.5-0.5B", "swapaug, len512", PRED.glob("lora-qwen2.5-0.5b__swapaug-len512__seed*__validation.npz")),
    ("LoRA Qwen2.5-0.5B", "plain, len512", PRED.glob("lora-qwen2.5-0.5b__plain-len512__seed*__validation.npz")),
    ("MiniLM tuned + classifier", "minilm_chunkmean_tuned", PRED.glob("embeddings__minilm_chunkmean_tuned__seed*__validation.npz")),
    ("DeBERTa-v3-xsmall", "as trained", (ROOT / "results").rglob("deberta*validation*.npz")),
]


def file_metrics(path):
    ids, p, y = load_predictions(path)
    p = np.clip(np.asarray(p, float), 1e-15, 1); p = p / p.sum(1, keepdims=True)
    y = np.asarray(y).astype(int); pred = p.argmax(1)
    tp = ((pred == 2) & (y == 2)).sum()
    return dict(ll=float(-np.mean(np.log(p[np.arange(len(y)), y]))), acc=float((pred == y).mean()),
                f1=float(f1_score(y, pred, average="macro")),
                tie_recall=float(tp / max((y == 2).sum(), 1)), tie_prec=float(tp / max((pred == 2).sum(), 1)),
                accA=float((pred[y == 0] == 0).mean()), accB=float((pred[y == 1] == 1).mean()),
                wrong=int((pred != y).sum()), n=len(y), tie_share=float((y == 2).mean()))


def agg(rows, key):
    v = np.array([r[key] for r in rows]); return v.mean(), (v.std(ddof=1) if len(v) > 1 else None)


def pm(m, s, d=5): return f"{m:.{d}f}" + (f" ± {s:.{d}f}" if s is not None else "")


# ---------- model rows ----------
res = {}
for label, variant, paths in GROUPS:
    paths = sorted(paths)
    if paths:
        res[(label, variant)] = [file_metrics(p) for p in paths]
        print(f"[found] {label} / {variant}: {len(paths)} file(s)")
    else:
        print(f"[skip ] {label} / {variant}: no prediction files")

extra, err, tie_bits = [], [], []
for (label, variant), rows in res.items():
    ll, ll_s = agg(rows, "ll"); acc, _ = agg(rows, "acc"); f1, _ = agg(rows, "f1")
    k = f" ({len(rows)} seeds)" if len(rows) > 1 else ""
    extra.append(f"| {label}{k} | {variant} | none | {pm(ll, ll_s)} | {ll - PRIOR_LL:+.5f} | {acc*100:.2f} % | {f1:.4f} | — | — |")
    tr, _ = agg(rows, "tie_recall"); tp_, _ = agg(rows, "tie_prec"); a_, _ = agg(rows, "accA"); b_, _ = agg(rows, "accB"); w, _ = agg(rows, "wrong")
    if "swapaug" in variant or "tuned" in label or "DeBERTa" in label:
        err.append(f"| {label} ({variant}) | {ll:.5f} | {acc*100:.2f} % | {f1:.4f} | {tr:.3f} | {a_*100:.2f} % | {b_*100:.2f} % | {w:,.0f} |")
        rec = [r["tie_recall"] for r in rows]
        rr = f"{min(rec):.3f}-{max(rec):.3f} across seeds" if len(rec) > 1 else f"{rec[0]:.3f}"
        tie_bits.append(f"{label} ({variant}): tie recall {rr}, tie precision {tp_:.3f}")
base = next(iter(res.values()))[0]["tie_share"] if res else 0.309
tie_sentence = ("For the neural/embedding models: " + "; ".join(tie_bits) + f", against a {base*100:.1f} % tie base rate "
                                                                            "(precision above the base rate means the tie predictions carry real information).") if tie_bits else ""

lora = res.get(("LoRA Qwen2.5-0.5B", "swapaug, len512")); emb = res.get(("MiniLM tuned + classifier", "minilm_chunkmean_tuned"))
vals = {}
if lora: m, s = agg(lora, "ll"); vals["LORA_SWAP_LL"] = pm(m, s, 4); lora_m = m
if emb: m, s = agg(emb, "ll"); vals["EMB_TUNED_LL"] = pm(m, s, 4); emb_m = m
for name, mm in (("LoRA", lora_m if lora else None), ("tuned MiniLM", emb_m if emb else None)):
    if mm is not None and mm < HGB_LL:
        sys.exit(f"STOP: {name} mean log loss {mm:.5f} beats numeric_hgb {HGB_LL}. The text 'both are worse than the "
                 "gradient-boosted model' (§1 finding 4, §9 item 1) is now false - edit those sentences, then rerun.")
if emb and emb_m >= 1.106242:
    print("WARNING: tuned MiniLM is not better than the original MiniLM row (1.1062); fix the 'narrows the gap' sentence in §1.")
if emb:
    d = LEN_ONLY_LL - emb_m
    vals["EMB_VS_LEN_SENTENCE"] = (f"The tuned encoder ({emb_m:.4f}) is {'marginally ' if d < 0.005 else ''}better than the single "
                                   f"length feature by {d:.4f}, so tuning recovers little beyond length.") if d > 0 else \
        f"A single length feature ({LEN_ONLY_LL}) still beats the tuned encoder ({emb_m:.4f}) too."
vals["EXTRA_ROWS"] = "\n".join(extra); vals["ERROR_ROWS"] = "\n".join(err); vals["TIE_SENTENCE"] = tie_sentence

# ---------- truncation table ----------
log = ROOT / "results/metrics/truncation_ablation_log.txt"
if log.exists():
    raw = log.read_bytes()
    text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8", "ignore")
    rows = re.findall(r"max_chars\s+(\d+)\s+log loss\s+([\d.]+)\s+acc\s+([\d.]+)", text)
    c = re.search(r"Using C = ([\d.]+)", text)
    if rows:
        tbl = ["| Max characters per response | Log loss | Accuracy |", "|---:|---:|---:|"]
        tbl += [f"| {int(a):,} | {float(b):.5f} | {float(cc)*100:.2f} % |" for a, b, cc in rows]
        vals["TRUNC_TABLE"] = "\n".join(tbl) + (f"\n\nTF-IDF + logistic regression, `C = {c.group(1)}` (train-CV selected) for every length." if c else "")
        print(f"[found] truncation log with {len(rows)} lengths")
else:
    print("[miss ] results/metrics/truncation_ablation_log.txt -> save the script's console output there")

# ---------- label conflicts (reproduces the §5.2 audit directly from train.csv) ----------
tr = ROOT / "data/raw/train.csv"
if tr.exists():
    df = pd.read_csv(tr); N = len(df)
    y = np.select([df.winner_model_a == 1, df.winner_model_b == 1], [0, 1], default=2)
    sw = df.response_a.values > df.response_b.values
    lo = np.where(sw, df.response_b.values, df.response_a.values); hi = np.where(sw, df.response_a.values, df.response_b.values)
    yc = np.where(sw & (y < 2), 1 - y, y)
    g = pd.DataFrame(dict(p=df.prompt.values, lo=lo, hi=hi, y=yc))
    sz = g.groupby(["p", "lo", "hi"]).y.agg(["size", "nunique"]); rep_ = sz[sz["size"] > 1]; conf = rep_[rep_["nunique"] > 1]
    minwrong = 0
    for (p_, lo_, hi_), r in conf.iterrows():
        sub = g[(g.p == p_) & (g.lo == lo_) & (g.hi == hi_)]
        minwrong += int(len(sub) - sub.y.value_counts().max())
    ng, nr, nc, rows_c = len(rep_), int(rep_["size"].sum()), len(conf), int(conf["size"].sum())
    print(f"[audit] repeated groups {ng} (report says 39), rows {nr} (123), conflicting groups {nc} (6)")
    if (ng, nr, nc) != (39, 123, 6):
        print(f"WARNING: recomputed audit ({ng} groups / {nr} rows / {nc} conflicting) differs from the §5.2 table "
              "(39 / 123 / 6). Update that table (and the 15.4 % figure) to the recomputed numbers, or check how the "
              "original audit grouped pairs, before submitting.")
    vals["CONFLICT_SENTENCE"] = (f"Only {nc} of {ng} repeated groups ({nc/ng:.1%}) contradict themselves. They contain {rows_c} rows "
                                 f"({rows_c/N:.2%} of the {N:,} labelled rows), and at least {minwrong} of those rows ({minwrong/N:.3%}) "
                                 "must be mislabelled, so provable noise is a very small share of the data.")

# ---------- manual audit ----------
sheet, key = ROOT / "results/metrics/noise_review_sheet.csv", ROOT / "results/metrics/noise_review_key.csv"
def kappa(a, b):
    cats = sorted(set(a) | set(b)); n = len(a); po = np.mean(np.array(a) == np.array(b))
    pe = sum((np.mean(np.array(a) == c)) * (np.mean(np.array(b) == c)) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0
if sheet.exists() and key.exists():
    s = pd.read_csv(sheet, encoding="utf-8-sig").merge(pd.read_csv(key), on="row_id")
    clean = lambda c: s[c].fillna("").astype(str).str.strip().str.lower()
    revs = []
    for c in ("reviewer_1", "reviewer_2"):
        v = clean(c)
        if (v == "").all():
            continue
        bad = sorted(set(v) - {"yes", "no", "unclear"})
        if (v == "").any() or bad:
            sys.exit(f"STOP: {c} must be filled for every row with yes / no / unclear (blank or invalid: {bad or 'blank rows'}).")
        revs.append(c)
    if revs:
        parts = []
        for c in revs:
            v = clean(c)
            rf = (v[s.group_type == "flagged"] == "no").mean(); rc = (v[s.group_type == "control"] == "no").mean()
            parts.append((c, rf, rc))
        nf, nc_ = (s.group_type == "flagged").sum(), (s.group_type == "control").sum()
        txt = (f"{len(revs)} reviewer(s) judged {nf} flagged and {nc_} label-matched random control rows, shuffled so the "
               "reviewer could not tell which were flagged. Share of labels judged implausible: " +
               "; ".join(f"reviewer {i+1}: flagged {a*100:.0f} % vs control {b*100:.0f} %" for i, (c, a, b) in enumerate(parts)) + ".")
        if len(revs) == 2:
            v1, v2 = (clean(c).tolist() for c in revs)
            txt += f" The reviewers agreed on {np.mean(np.array(v1) == np.array(v2))*100:.0f} % of rows (Cohen's kappa = {kappa(v1, v2):.2f})."
        mf = np.mean([a for _, a, _ in parts]); mc = np.mean([b for _, _, b in parts])
        txt += (" Flagged rows contain noticeably more implausible labels than random rows, so part of the flagged set is likely true noise, "
                "yet removing it still did not improve log loss." if mf > mc + 0.10 else
                " Flagged rows are not clearly more implausible than random rows, which is consistent with hard-but-valid labels.")
        vals["MANUAL_AUDIT"] = txt
    else:
        print("[wait ] review sheet exists but no reviewer column is filled yet")
else:
    print("[miss ] run scripts/make_noise_review_sheet.py and have the sheet filled")

# ---------- write ----------
out = (ROOT / "reports/avani_results_template.md").read_text(encoding="utf-8")
for k, v in vals.items():
    out = out.replace("{{" + k + "}}", v) if v else "\n".join(l for l in out.split("\n") if "{{" + k + "}}" not in l)
(ROOT / "reports/avani_results.md").write_text(out, encoding="utf-8")
left = sorted(set(re.findall(r"\{\{[A-Z_]+\}\}", out)))
print("\nWrote reports/avani_results.md")
print("Placeholders still open:", left if left else "none")
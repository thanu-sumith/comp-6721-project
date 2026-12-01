"""Encoder fine-tuning (proposal section 4): DeBERTa-v3 with a 3-way head on (prompt, A, B).

Designed for a free Kaggle (T4/P100) or Colab GPU. Same split, same label order, same output
format as every other model, so run_calibration.py / run_risk_coverage.py / summarize_results.py
pick the result up automatically.

Input text:  [CLS] prompt [SEP] response A [SEP] response B [SEP], each field truncated to its
own token budget so a very long prompt cannot push out response B.
Swap augmentation: every training pair is also presented as (B, A) with labels 0<->1; at
inference the two orderings are averaged (proposal "Techniques").
Uses TRAIN rows only for fitting (optionally a random subset of prompt GROUPS via
--train-fraction, which is the pilot the E3 learning curves recommend). Validation is scored
once at the end of each epoch for monitoring and the LAST epoch is reported (no best-epoch
picking on validation). The local test partition is scored only with --score-test, which
writes a separate file for scripts/run_local_test.py; use it once, for the final model.

Setup on Kaggle/Colab
  !pip install -q transformers sentencepiece accelerate
  # upload train.csv and the team's data/splits/{split_ids.csv,manifest.json} next to the repo
  !python scripts/finetune_deberta.py --train-fraction 0.25 --epochs 2 --max-len 768 --seed 42
Outputs
  results/predictions/deberta__swapaug__seed<k>__validation.npz
  results/metrics/deberta_swapaug_validation.json
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiment import load_split, pred_path, save_predictions, write_json  # noqa: E402
from src.kaggle_test import load_test_texts, save_kaggle_probs  # noqa: E402
from src.metrics import bootstrap_log_loss_ci, normalize, summarize  # noqa: E402
from src.models import SWAP_PERM, swap_labels  # noqa: E402


def encode(tok, prompts, a_list, b_list, max_len, swap=False):
    """Token-budgeted concatenation: prompt gets 1/4, each response 3/8 of the budget."""
    bp, br = max_len // 4, (max_len - max_len // 4 - 4) // 2
    ids = []
    for p, a, b in zip(prompts, a_list, b_list):
        if swap:
            a, b = b, a
        f = lambda t, n: tok(t, add_special_tokens=False, truncation=True, max_length=n)["input_ids"]
        seq = ([tok.cls_token_id] + f(p, bp) + [tok.sep_token_id] + f(a, br)
               + [tok.sep_token_id] + f(b, br) + [tok.sep_token_id])
        ids.append(seq)
    return ids


def batchify(ids, pad_id, device):
    import torch
    n = max(len(s) for s in ids)
    x = torch.full((len(ids), n), pad_id, dtype=torch.long)
    m = torch.zeros((len(ids), n), dtype=torch.long)
    for i, s in enumerate(ids):
        x[i, :len(s)] = torch.tensor(s); m[i, :len(s)] = 1
    return x.to(device), m.to(device)


def predict(model, ids, pad_id, device, bs):
    import torch
    model.eval()
    order = np.argsort([len(s) for s in ids])  # length-sorted batches = much faster inference
    out = np.zeros((len(ids), 3), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(ids), bs):
            idx = order[i:i + bs]
            x, m = batchify([ids[j] for j in idx], pad_id, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(input_ids=x, attention_mask=m).logits
            out[idx] = torch.softmax(logits.float(), dim=-1).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--splits", default=None)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--model", default="microsoft/deberta-v3-small")
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--train-fraction", type=float, default=0.25, help="fraction of train PROMPT GROUPS")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--score-test", action="store_true",
                    help="ALSO write test-partition probabilities (final model only, once).")
    ap.add_argument("--kaggle-test", default=None, help="path to Kaggle test.csv: write test probabilities")
    ap.add_argument("--tag", default="", help="suffix for the variant name, e.g. len256 (truncation ablation)")
    ap.add_argument("--dry-run", type=int, default=0, help="use only N train rows (smoke test)")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, "| model:", args.model)

    df, fingerprint, split = load_split(args.data, args.splits)
    y = df.label.to_numpy()
    tr, va, te = ((split == s).to_numpy() for s in ["train", "validation", "test"])
    itr = np.where(tr)[0]
    if args.train_fraction < 1.0:  # whole prompt groups, never split a prompt
        rng = np.random.default_rng(args.seed)
        groups = df.prompt_group.to_numpy()[itr]
        ug = np.unique(groups)
        keep = set(rng.choice(ug, int(len(ug) * args.train_fraction), replace=False))
        itr = itr[np.array([g in keep for g in groups])]
    if args.dry_run:
        itr = itr[:args.dry_run]
    print(f"training rows: {len(itr):,} ({args.train_fraction:.0%} of train groups)")

    tok = AutoTokenizer.from_pretrained(args.model)
    P, A, B = (df[c].tolist() for c in ["prompt_text", "response_a_text", "response_b_text"])
    sel = lambda L, idx: [L[i] for i in idx]
    t0 = time.time()
    tr_ids = (encode(tok, sel(P, itr), sel(A, itr), sel(B, itr), args.max_len)
              + encode(tok, sel(P, itr), sel(A, itr), sel(B, itr), args.max_len, swap=True))
    y_tr = np.concatenate([y[itr], swap_labels(y[itr])])
    iva = np.where(va)[0][:args.dry_run] if args.dry_run else np.where(va)[0]
    va_ids = encode(tok, sel(P, iva), sel(A, iva), sel(B, iva), args.max_len)
    va_ids_sw = encode(tok, sel(P, iva), sel(A, iva), sel(B, iva), args.max_len, swap=True)
    print(f"tokenised in {time.time() - t0:.0f}s")

    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * int(np.ceil(len(tr_ids) / (args.batch_size * args.grad_accum)))
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    pad = tok.pad_token_id

    def score_val():
        p1 = predict(model, va_ids, pad, device, args.batch_size * 4)
        p2 = predict(model, va_ids_sw, pad, device, args.batch_size * 4)[:, SWAP_PERM]
        return normalize(0.5 * (p1 + p2))

    for epoch in range(args.epochs):
        model.train()
        perm = np.random.default_rng(args.seed + epoch).permutation(len(tr_ids))
        run_loss, n_b = 0.0, 0
        for k in range(0, len(perm), args.batch_size):
            idx = perm[k:k + args.batch_size]
            x, m = batchify([tr_ids[j] for j in idx], pad, device)
            lab = torch.tensor(y_tr[idx], device=device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = torch.nn.functional.cross_entropy(model(input_ids=x, attention_mask=m).logits.float(), lab)
            scaler.scale(loss / args.grad_accum).backward()
            n_b += 1; run_loss += loss.item()
            if n_b % args.grad_accum == 0:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(); sched.step()
            if n_b % 200 == 0:
                print(f"  epoch {epoch + 1} batch {n_b}  train loss {run_loss / 200:.4f}"); run_loss = 0.0
        p = score_val()
        s = summarize(y[iva], p)
        print(f"epoch {epoch + 1}: validation log loss {s['log_loss']:.5f}  acc {s['accuracy']:.4f}  "
              f"({(time.time() - t0) / 60:.1f} min)")

    # LAST epoch is reported -- no best-epoch selection on validation.
    s["log_loss_ci95"] = bootstrap_log_loss_ci(y[iva], p, df.prompt_group.to_numpy()[iva])
    save_predictions(pred_path(Path(args.results), "deberta", "swapaug" + (f"_{args.tag}" if args.tag else ""), args.seed),
                     df.id.to_numpy()[iva], p, y[iva])
    write_json(Path(args.results) / "metrics" / f"deberta_swapaug{'_' + args.tag if args.tag else ''}_validation.json", {
        "model": "deberta", "variant": "swapaug" + (f"_{args.tag}" if args.tag else ""), "base_model": args.model, "partition": "validation",
        "dataset_sha256": fingerprint, "train_fraction": args.train_fraction, "train_rows": int(len(itr)),
        "max_len": args.max_len, "epochs": args.epochs, "lr": args.lr,
        "effective_batch": args.batch_size * args.grad_accum, "seed": args.seed,
        "device": str(device), "dry_run": bool(args.dry_run), "validation_metrics": s})
    if args.score_test:
        ite = np.where(te)[0]
        t1 = encode(tok, sel(P, ite), sel(A, ite), sel(B, ite), args.max_len)
        t2 = encode(tok, sel(P, ite), sel(A, ite), sel(B, ite), args.max_len, swap=True)
        pt = normalize(0.5 * (predict(model, t1, pad, device, args.batch_size * 4)
                              + predict(model, t2, pad, device, args.batch_size * 4)[:, SWAP_PERM]))
        save_predictions(pred_path(Path(args.results), "deberta", "swapaug", args.seed, "test"),
                         df.id.to_numpy()[ite], pt, y[ite])
        print("Wrote test-partition probabilities. Now run scripts/run_local_test.py --npz ... once.")
    if args.kaggle_test:
        tids, tp, ta, tb = load_test_texts(args.kaggle_test)
        k1 = encode(tok, tp, ta, tb, args.max_len); k2 = encode(tok, tp, ta, tb, args.max_len, swap=True)
        pk = normalize(0.5 * (predict(model, k1, pad, device, args.batch_size * 4)
                              + predict(model, k2, pad, device, args.batch_size * 4)[:, SWAP_PERM]))
        print("Wrote", save_kaggle_probs(args.results, "deberta__swapaug", tids, pk))
    print("Done.")


if __name__ == "__main__":
    main()

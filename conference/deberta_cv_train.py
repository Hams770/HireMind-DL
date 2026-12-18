"""Item 12 for the platform model: retrain DeBERTa-v3-small (knowledge line + evidence selection, 512 tokens) on the
CV-disjoint split, on CPU, and test the checkpoint chosen on validation once.

Protocol copied from Senior-2 experiments/07_deberta_m7/code/c_stage2_deberta_gpu.py (the run that produced the
platform's model): AdamW lr 3e-5, batch 16, 5 epochs, linear decay with 6% warm-up, gradient clipping 1.0, validation
after every epoch, best validation macro-F1 kept. Reviewed training labels (D1) are applied to the training rows that
were reviewed; reviewed rows that fall into validation or test keep their original labels, like every other
validation and test row. Differences: CPU fp32 instead of GPU fp16, and the CV-disjoint split.

GitHub jobs stop after 6 h, so training saves its state after an epoch when the next one would pass --budget-h and a
later job continues with --resume. No CV or job text is written to disk; only metrics are saved.

    python conference/deberta_cv_train.py --seed 42 [--resume state.pt] [--budget-h 4.6]
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, S2, environment, frames, load_config, metrics, save  # noqa: E402
from deberta_test import L, MODEL, REV, build_inputs  # noqa: E402

EPOCHS, BATCH, LR = 5, 16, 3e-5


def encode(tok, cvs, jobs):
    e = tok(cvs, jobs, truncation="longest_first", max_length=L, padding="max_length", return_tensors="pt")
    return e["input_ids"], e["attention_mask"]


@torch.inference_mode()
def predict(model, X, M, batch=32):
    model.eval()
    return torch.cat([model(input_ids=X[o:o + batch], attention_mask=M[o:o + batch]).logits.float().softmax(-1)
                      for o in range(0, len(X), batch)]).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--resume", default="")
    ap.add_argument("--budget-h", type=float, default=4.6, help="hours of training allowed in this job")
    a = ap.parse_args()
    t_job = time.time()
    torch.set_num_threads(os.cpu_count() or 4)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    f = frames(load_config(), "cv")
    tr, va, te = f["train"].copy(), f["validation"], f["test"]
    ov = pd.read_csv(S2 / "experiments/06_supervisor_plan/A5_label_overlay_D1/train_labels_v1.csv").set_index("row_uid")
    hit = tr.row_uid.isin(ov.index)
    new = tr.loc[hit, "row_uid"].map(ov.label_id).astype(int)
    n_changed = int((new != tr.loc[hit, "label_id"]).sum())
    tr.loc[hit, "label_id"] = new
    print(f"D1 overlay: {int(hit.sum())} training rows covered, {n_changed} labels changed", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    t0 = time.time()
    X = {p: encode(tok, *build_inputs(d, tok)) for p, d in (("train", tr), ("validation", va), ("test", te))}
    print(f"inputs built in {time.time() - t0:.0f} s", flush=True)
    ytr = torch.tensor(tr.label_id.to_numpy())
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REV, num_labels=3)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    steps = EPOCHS * int(np.ceil(len(tr) / BATCH))
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    g = torch.Generator().manual_seed(a.seed)
    step, best, best_state, log, start_ep, t_before = 0, -1.0, None, [], 0, 0.0
    if a.resume and Path(a.resume).exists():
        R = torch.load(a.resume, weights_only=False)
        model.load_state_dict(R["model"]); opt.load_state_dict(R["opt"]); sch.load_state_dict(R["sch"])
        g.set_state(R["g"]); torch.set_rng_state(R["rng"])
        step, best, best_state, log, start_ep, t_before = R["step"], R["best"], R["best_state"], R["log"], R["next_ep"], R["train_seconds"]
        print(f"resumed before epoch {start_ep + 1}, step {step}, best validation macro-F1 {best:.2f}", flush=True)
        del R
    Xi, Xm = X["train"]
    t_train = time.time()
    for ep in range(start_ep, EPOCHS):
        t_ep = time.time()
        model.train()
        perm = torch.randperm(len(tr), generator=g)
        for off in range(0, len(tr), BATCH):
            ix = perm[off:off + BATCH]
            loss = model(input_ids=Xi[ix], attention_mask=Xm[ix], labels=ytr[ix]).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
            step += 1
            if step % 25 == 0:
                print(f"step {step}/{steps} loss {loss.item():.4f} s/step {(time.time() - t_ep) / (off // BATCH + 1):.1f}", flush=True)
        m = metrics(va.label_id, predict(model, *X["validation"]).argmax(1))
        log.append({"epoch": ep + 1, "step": step, "validation": m, "epoch_seconds": round(time.time() - t_ep)})
        print(f"epoch {ep + 1}: validation acc {m['accuracy']:.2f} macro-F1 {m['macro_f1']:.2f} GF recall {m['good_fit_recall']:.2f}", flush=True)
        if m["macro_f1"] > best:
            best, best_state = m["macro_f1"], {k: v.detach().clone() for k, v in model.state_dict().items()}
        ep_h = (time.time() - t_ep) / 3600
        if ep + 1 < EPOCHS and (time.time() - t_job) / 3600 + ep_h > a.budget_h:
            OUT.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(), "g": g.get_state(),
                        "rng": torch.get_rng_state(), "step": step, "best": best, "best_state": best_state, "log": log,
                        "next_ep": ep + 1, "train_seconds": t_before + time.time() - t_train}, OUT / "resume.pt")
            (OUT / "CONTINUE").write_text(str(ep + 1))
            print(f"time budget reached after epoch {ep + 1}: state saved for the next job", flush=True)
            return
    best_epoch = max(log, key=lambda r: r["validation"]["macro_f1"])["epoch"]  # first best wins ties, as in training
    model.load_state_dict(best_state)
    res = {"name": f"deberta_cv_s{a.seed}", "kind": "deberta", "split": "cv", "seed": a.seed, "max_len": L,
           "protocol": "Senior-2 M7 DeBERTa protocol (lr 3e-5, batch 16, 5 epochs, best validation macro-F1), CPU fp32",
           "d1_rows_covered": int(hit.sum()), "d1_labels_changed": n_changed, "best_epoch": best_epoch,
           "epoch_log": log, "train_seconds": round(t_before + time.time() - t_train), "env": environment(),
           "validation": next(r["validation"] for r in log if r["epoch"] == best_epoch)}
    res["test"] = metrics(te.label_id, predict(model, *X["test"]).argmax(1))
    save(res["name"], res)
    print("test", {k: round(res["test"][k], 2) for k in ("accuracy", "macro_f1", "good_fit_recall")}, flush=True)


if __name__ == "__main__":
    main()

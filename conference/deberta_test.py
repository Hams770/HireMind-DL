"""Item 3: score every DeBERTa-v3-small seed (42-49, knowledge + evidence, reviewed training labels D1) on test.

Each seed's published weights (github.com/RAWANKHOJAH/HireMind-DeBERTa-512, release deberta-512-weights-v1) are
checked against the SHA-256 manifest in Senior-2, scored on validation first (must reproduce the recorded result,
CPU fp32 against the GPU fp16 training run), then on test once. Inputs are built exactly as the platform builds
them (Senior-2 backend/app/fit_input: Knowledge v1 line + B4 evidence selection, 512 tokens).

    python conference/deberta_test.py --seed 46
"""
import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, S2, environment, frames, load_config, metrics, save, sha256  # noqa: E402

MODEL, REV, L = "microsoft/deberta-v3-small", "a36c739020e01763fe789b4b85e2df55d6180012", 512
URL = "https://github.com/RAWANKHOJAH/HireMind-DeBERTa-512/releases/download/deberta-512-weights-v1/{f}"


def load_deberta(seed, path=None):
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
    f = f"M7_deberta_kev_D1_s{seed}_best.pt"
    man = json.loads((S2 / "experiments/07_deberta_m7/runs/deberta_512_weights_manifest.json").read_text())
    path = Path(path or (OUT / f))
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL.format(f=f), path)
    assert sha256(path) == man[f]["sha256"], f"{f}: SHA-256 mismatch"
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    cfg = AutoConfig.from_pretrained(MODEL, revision=REV, num_labels=3)
    model = AutoModelForSequenceClassification.from_config(cfg, attn_implementation="eager")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.eval(), tok, path


def build_inputs(d, tok):
    """Same steps as Senior-2 experiments/07_deberta_m7/code/c_test_deberta_s46.py and backend/app/fit_model.py."""
    import b4_select
    from b4_select import assemble, select_pair
    from knowledge_v1_ORIGINAL import features, knowledge_line
    from structured_extractor import structure_pair
    b4_select.MAXLEN = L
    cvs, jobs = [], []
    for r in d.itertuples():
        cv, jd = r.resume_text or "", r.job_description_text or ""
        kl = knowledge_line(features(cv, jd)) + "\n"
        sel = select_pair(cv, jd, tok, structure_pair(r.row_uid, cv, jd), None,
                          reserve=len(tok(kl, add_special_tokens=False)["input_ids"]))
        tcv, tjd = assemble(cv, jd, sel)
        cvs.append(tcv)
        jobs.append(kl + tjd)
    return cvs, jobs


@torch.inference_mode()
def predict(model, tok, cvs, jobs, batch=16):
    probs = []
    for o in range(0, len(cvs), batch):
        e = tok(cvs[o:o + batch], jobs[o:o + batch], truncation="longest_first", max_length=L,
                padding="max_length", return_tensors="pt")
        probs.append(model(input_ids=e["input_ids"], attention_mask=e["attention_mask"]).logits.float().softmax(-1))
    return torch.cat(probs).numpy()


def recorded_validation(seed):
    f = S2 / f"experiments/07_deberta_m7/runs/M7_deberta_kev_D1_s{seed}/C_stage2_m7_validation.csv"
    r = pd.read_csv(f).iloc[0]
    return {"accuracy": float(r.accuracy_pct), "macro_f1": float(r.macro_f1_pct), "good_fit_recall": float(r.good_fit_recall_pct)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 4)
    model, tok, path = load_deberta(a.seed)
    f = frames(load_config(), "orig")
    res = {"name": f"deberta_orig_s{a.seed}", "kind": "deberta", "split": "orig", "seed": a.seed,
           "weights": path.name, "weights_sha256": sha256(path), "env": environment()}
    for p in ("validation", "test"):
        cvs, jobs = build_inputs(f[p], tok)
        prob = predict(model, tok, cvs, jobs)
        res[p] = metrics(f[p].label_id, prob.argmax(1))
        if p == "validation":
            rec = recorded_validation(a.seed)
            res["validation_recorded_gpu_fp16"] = rec
            res["validation_accuracy_difference"] = abs(res[p]["accuracy"] - rec["accuracy"])
            if res["validation_accuracy_difference"] > 0.5:
                save(res["name"], {**res, "stopped": "validation not reproduced; test not read"})
                sys.exit("validation not reproduced")
    path.unlink()
    save(res["name"], res)


if __name__ == "__main__":
    main()

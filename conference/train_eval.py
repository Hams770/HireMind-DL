"""Train one model with the frozen protocol, keep the best validation checkpoint, then score it once on test.

kinds:
    M0         BERT-Tiny, cross-entropy (the paper's M0); 256 tokens unless HIREMIND_MAX_LEN=512
    knowledge  BERT-Tiny + the platform's Knowledge v1 line, 512 tokens (Senior Project II model M4)
    teacher    BERT-base, selected learning rate, seed 42; also caches its training logits for M1
    M1         BERT-Tiny distilled from the cached teacher logits (lr 5e-5, T = 2, alpha 0.5)
For M1 and knowledge the selected checkpoint is also quantized exactly like the paper's M2
(dynamic INT8 Linear + 8-bit weight-only embeddings, no retraining) and scored again.

The hyperparameters are the paper's selected ones (configs/experiment.json); they are not searched again.

    python conference/train_eval.py --split cv --kind M0 --seed 42
    HIREMIND_MAX_LEN=512 python conference/train_eval.py --split orig --kind knowledge --seed 45
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, environment, frames, load_config, metrics, save, sha256, with_knowledge  # noqa: E402
from hiremind_dl.benchmark import state_size_bytes  # noqa: E402
from hiremind_dl.data import as_dataset, tokenize  # noqa: E402
from hiremind_dl.evaluation import evaluate  # noqa: E402
from hiremind_dl.models import build_model  # noqa: E402
from hiremind_dl.quantization import quantize  # noqa: E402
from hiremind_dl.training import train_run  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["orig", "cv"], required=True)
    ap.add_argument("--kind", choices=["M0", "knowledge", "teacher", "M1"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--teacher-logits", help="teacher_<split>_train_logits.pt (for M1)")
    a = ap.parse_args()
    cfg = load_config()
    max_len = cfg["tokenization"]["max_len"]
    if a.kind == "knowledge":
        assert max_len == 512, "set HIREMIND_MAX_LEN=512 for the knowledge model"
    torch.set_num_threads(os.cpu_count() or 4)
    f = frames(cfg, a.split)
    if a.kind == "knowledge":
        f = {p: with_knowledge(d) for p, d in f.items()}
    tok_src = cfg["student"]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tok_src["name"], revision=tok_src["revision"])
    ds = {p: as_dataset(tokenize(d, tok, max_len)) for p, d in f.items()}
    tc = cfg["training"]
    tc["updates"] = tc["epochs"] * -(-len(ds["train"]) // tc["batch"])
    model_kind = "M0" if a.kind == "knowledge" else a.kind
    sel = cfg["selected"]
    lr = sel["teacher"]["lr"] if a.kind == "teacher" else sel["M1"]["lr"] if a.kind == "M1" else sel["M0"]["lr"]
    teacher, temperature = None, None
    if a.kind == "M1":
        cache = torch.load(a.teacher_logits, weights_only=True)
        assert cache["row_uids"] == f["train"].row_uid.tolist(), "teacher logits are for other training rows"
        teacher, temperature = cache["logits"], sel["M1"]["temperature"]
    info, state = train_run(model_kind, lr, a.seed, cfg, ds["train"], ds["validation"], "cpu", teacher, temperature)
    model = build_model(model_kind, cfg, a.seed)
    model.load_state_dict(state)
    model.eval()
    name = f"{a.kind}_{a.split}_L{max_len}_s{a.seed}"
    res = {"name": name, "split": a.split, "kind": a.kind, "seed": a.seed, "max_len": max_len, "lr": lr,
           "temperature": temperature, "best_step": info["best"]["step"], "updates": info["updates"],
           "train_seconds": round(info["seconds"]), "train_rows": len(ds["train"]), "env": environment(),
           "history": info["history"], "size_MB": state_size_bytes(model) / 1e6}
    for p in ("validation", "test"):
        _, logits, pred = evaluate(model, ds[p], "cpu", 64)
        res[p] = metrics(f[p].label_id, pred)
    if a.kind in ("M1", "knowledge"):
        m = build_model(model_kind, cfg, a.seed)
        m.load_state_dict(state)
        q = quantize(m.eval(), "both")
        res["int8_size_MB"] = state_size_bytes(q) / 1e6
        for p in ("validation", "test"):
            _, _, pred = evaluate(q, ds[p], "cpu", 64)
            res[f"int8_{p}"] = metrics(f[p].label_id, pred)
    OUT.mkdir(parents=True, exist_ok=True)
    wpath = OUT / f"{name}.pt"
    torch.save(state, wpath)
    res["weights_sha256"] = sha256(wpath)
    if a.kind == "teacher":
        _, logits, _ = evaluate(model, ds["train"], "cpu", 64)
        torch.save({"logits": logits, "row_uids": f["train"].row_uid.tolist(), "teacher": name},
                   OUT / f"teacher_{a.split}_train_logits.pt")
        wpath.unlink()  # 438 MB; only the logits are needed downstream
        res["weights_sha256"] = None
    save(name, res)


if __name__ == "__main__":
    main()

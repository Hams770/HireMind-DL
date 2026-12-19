"""Item 14: quantize BERT-Tiny + knowledge and time the FULL prediction pipeline, not only the model.

One process per model (so the peak memory is that model's own), one CPU thread, batch size 1, as in the paper's
benchmark. For every pair the pipeline is: raw CV and job text -> knowledge line from the full texts (and, for
DeBERTa, evidence selection) -> tokenization -> model -> probabilities. Each stage is also timed on its own.
Examples: validation pairs sampled with random_state 42 (the test split is not used for timing).

models:
    knowledge_fp32  BERT-Tiny + Knowledge v1, seed 42 (the platform's fallback model, Senior-2 backend/models)
    knowledge_int8  the same weights quantized like the paper's M2 (dynamic INT8 Linear + 8-bit embeddings)
    m0_fp32         the paper's M0 seed 42 (256 tokens, no knowledge line)
    deberta_fp32    DeBERTa-v3-small + knowledge + evidence, seed 46 (the platform's final model)

    python conference/pipeline_cost.py --model knowledge_int8
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import S2, environment, frames, load_config, metrics, save, sha256, with_knowledge  # noqa: E402
from hiremind_dl.benchmark import rss_mib, state_size_bytes  # noqa: E402
from hiremind_dl.quantization import quantize  # noqa: E402

CARD = json.loads((S2 / "backend/models/fit_model.json").read_text())


def tiny(weights_file, expected_sha):
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
    name, rev = "google/bert_uncased_L-2_H-128_A-2", "30b0a37ccaaa32f332884b96992754e246e48c5f"
    p = S2 / "backend/models" / weights_file
    assert sha256(p) == expected_sha, p
    tok = AutoTokenizer.from_pretrained(name, revision=rev)
    m = AutoModelForSequenceClassification.from_config(AutoConfig.from_pretrained(name, revision=rev, num_labels=3),
                                                       attn_implementation="eager")
    m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True), strict=True)
    return m.eval(), tok


def timed(fn, items, warmup, n):
    for i in range(warmup):
        fn(items[i % len(items)])
    xs = []
    for i in range(n):
        t = time.perf_counter()
        fn(items[i % len(items)])
        xs.append(1000 * (time.perf_counter() - t))
    q1, q3 = np.percentile(xs, [25, 75])
    return {"median_ms": float(np.median(xs)), "q1_ms": float(q1), "q3_ms": float(q3), "mean_ms": float(np.mean(xs)), "n": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["knowledge_fp32", "knowledge_int8", "m0_fp32", "deberta_fp32"])
    a = ap.parse_args()
    torch.set_num_threads(1)
    from knowledge_v1_ORIGINAL import features, knowledge_line
    cfg = load_config()
    f = frames(cfg, "orig")
    rss0 = rss_mib()
    cards = {c["name"]: c for c in CARD["models"]}
    res = {"name": f"pipeline_{a.model}", "model": a.model, "threads": 1, "batch_size": 1, "env": environment()}
    if a.model.startswith("knowledge") or a.model == "m0_fp32":
        if a.model == "m0_fp32":
            m, tok = tiny("M0_s42_lr0.0001.pt", "6ac7862edea03cba6c9f7854c45f7c7fc470b0c54518ebb8791f571f08997d71")
            L, use_k = 256, False
        else:
            c = cards["M4_bert_tiny_knowledge_s42"]
            m, tok = tiny(c["weights_file"], c["weights_sha256"])
            L, use_k = 512, True
        if a.model == "knowledge_int8":
            m = quantize(m, "both")
        res["size_MB"] = state_size_bytes(m) / 1e6
        res["parameters"] = None if a.model == "knowledge_int8" else sum(p.numel() for p in m.parameters())

        def build(cv, job):
            return (cv, knowledge_line(features(cv, job)) + "\n" + job) if use_k else (cv, job)

        def enc(pair):
            return tok(pair[0], pair[1], truncation="longest_first", max_length=L, padding="max_length", return_tensors="pt")

        @torch.inference_mode()
        def run(e):
            return m(**e).logits.softmax(-1)

        # quality of exactly this model on validation and test (all pairs, batched)
        for p in ("validation", "test"):
            d = with_knowledge(f[p]) if use_k else f[p]
            pred = []
            with torch.inference_mode():
                for o in range(0, len(d), 64):
                    b = d.iloc[o:o + 64]
                    e = tok(b.resume_text.tolist(), b.job_description_text.tolist(), truncation="longest_first",
                            max_length=L, padding="max_length", return_tensors="pt")
                    pred += m(**e).logits.argmax(-1).tolist()
            res[p] = metrics(d.label_id, pred)
        n_warm, n_timed = 30, 200
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from deberta_test import build_inputs, load_deberta
        m, tok, path = load_deberta(46)
        res["size_MB"] = state_size_bytes(m) / 1e6
        res["parameters"] = sum(p.numel() for p in m.parameters())
        L = 512
        import b4_select
        from b4_select import assemble, select_pair
        from structured_extractor import structure_pair
        b4_select.MAXLEN = L

        def build(cv, job):
            kl = knowledge_line(features(cv, job)) + "\n"
            sel = select_pair(cv, job, tok, structure_pair("pair", cv, job), None,
                              reserve=len(tok(kl, add_special_tokens=False)["input_ids"]))
            tcv, tjob = assemble(cv, job, sel)
            return tcv, kl + tjob

        def enc(pair):
            e = tok(pair[0], pair[1], truncation="longest_first", max_length=L, padding="max_length", return_tensors="pt")
            return {"input_ids": e["input_ids"], "attention_mask": e["attention_mask"]}

        @torch.inference_mode()
        def run(e):
            return m(**e).logits.softmax(-1)

        n_warm, n_timed = 5, 60
    v = f["validation"].sample(n=100, random_state=42)
    pairs = list(zip(v.resume_text, v.job_description_text))
    built = [build(*p) for p in pairs]
    encoded = [enc(b) for b in built]
    res["timing"] = {
        "input_building_ms": timed(lambda p: build(*p), pairs, n_warm, n_timed),
        "tokenization_ms": timed(enc, built, n_warm, n_timed),
        "model_only_ms": timed(run, encoded, n_warm, n_timed),
        "full_pipeline_ms": timed(lambda p: run(enc(build(*p))), pairs, n_warm, n_timed),
    }
    res["max_len"] = L
    res["peak_process_MiB"] = rss_mib("VmHWM")
    res["process_MiB_before_model"] = rss0
    save(res["name"], res)


if __name__ == "__main__":
    main()

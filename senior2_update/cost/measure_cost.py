"""Cost of the Senior Project II models, measured the same way as the paper (Section 6).

For each model: parameter count, serialized state size and model-only CPU latency
(1 thread, batch 1, inputs padded to the model's length, the paper's 20 fixed validation
pairs, 30 warm-up and 200 timed calls). All models are timed in one session on one machine,
so the rows are comparable with each other; they are not comparable with the paper's
Colab CPU numbers. The knowledge line and evidence selection are text preprocessing done
before the model; their time is not included (inputs have the same padded length).

Run from the repository root:  python senior2_update/cost/measure_cost.py
Writes senior2_update/results/cost.json and prints a table.
"""
import hashlib
import json
import platform
import sys
import urllib.request
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from hiremind_dl.benchmark import cpu_benchmark, state_size_bytes  # noqa: E402
from hiremind_dl.data import download_raw, load_manifest, read_raw, split_frame  # noqa: E402

S2 = "https://raw.githubusercontent.com/Hams770/Senior-2/e4cfbdf3f0ddaa1e23ab073a2942f145e7899c81/"
DEB = ("https://raw.githubusercontent.com/RAWANKHOJAH/HireMind-DeBERTa-512/"
       "6191a75adf566e34f672ebf06e6a4bc8e83541d4/weights/M7_deberta_kev_D1_s46_best.pt.part0{}")
TINY = ("google/bert_uncased_L-2_H-128_A-2", "30b0a37ccaaa32f332884b96992754e246e48c5f")
DEBERTA = ("microsoft/deberta-v3-small", "a36c739020e01763fe789b4b85e2df55d6180012")

MODELS = [
    dict(name="M0, 256 tokens (paper)", base=TINY, max_len=256,
         urls=[S2 + "backend/models/M0_s42_lr0.0001.pt"],
         sha256="6ac7862edea03cba6c9f7854c45f7c7fc470b0c54518ebb8791f571f08997d71"),
    dict(name="M0, 512 tokens", base=TINY, max_len=512,
         urls=[S2 + "experiments/02_m0_512_tokens/weights/M0_L512_s42.pt"],
         sha256="dcae9c17d21b2b8e3d9f4d687d19980ee8cce45e40f508ff328ee3a4454e0a0f"),
    dict(name="BERT-Tiny + knowledge, 512", base=TINY, max_len=512,
         urls=[S2 + "backend/models/M4_bert_tiny_knowledge_s42.pt"],
         sha256="cdd6b38503d708ecb9acd8a4be387893367013675e445b1693c56f9a6ada4d8b"),
    dict(name="DeBERTa-v3-small + knowledge + evidence, 512", base=DEBERTA, max_len=512,
         urls=[DEB.format(i) for i in range(7)],
         sha256="4a3bdaf3696209d8ce82a9ff94e82c1749168f8f5192dacba02150f768c5d512"),
]
WEIGHTS = ROOT / "senior2_update" / "cost" / "weights"   # git-ignored


def fetch(m):
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    out = WEIGHTS / (hashlib.md5(m["name"].encode()).hexdigest()[:8] + ".pt")
    if not out.exists() or hashlib.sha256(out.read_bytes()).hexdigest() != m["sha256"]:
        with open(out, "wb") as f:
            for u in m["urls"]:
                with urllib.request.urlopen(u) as r:
                    f.write(r.read())
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    if digest != m["sha256"]:
        raise SystemExit(f"{m['name']}: checksum {digest} != {m['sha256']}")
    return out


def build(m, path):
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
    name, rev = m["base"]
    tok = AutoTokenizer.from_pretrained(name, revision=rev)
    cfg = AutoConfig.from_pretrained(name, revision=rev, num_labels=3)
    model = AutoModelForSequenceClassification.from_config(cfg, attn_implementation="eager")
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("model_state_dict", state) if isinstance(state, dict) else state
    model.load_state_dict(state, strict=True)
    return model.eval(), tok


def main():
    cfg = json.loads((ROOT / "configs" / "experiment.json").read_text())
    raw = {"train": read_raw(download_raw(cfg, "train"))}
    val = split_frame(raw, load_manifest(cfg), "validation", cfg["dataset"]["rows"]["validation"])
    sample = val.sample(n=cfg["benchmark"]["examples"], random_state=42)   # as in the paper
    pairs = list(zip(sample.resume_text, sample.job_description_text))

    rows = []
    for m in MODELS:
        model, tok = build(m, fetch(m))
        run_cfg = dict(cfg, tokenization=dict(cfg["tokenization"], max_len=m["max_len"]))
        b = cpu_benchmark(model, tok, pairs, run_cfg)
        rows.append(dict(model=m["name"], weights_sha256=m["sha256"], max_len=m["max_len"],
                         params=sum(p.numel() for p in model.parameters()),
                         state_MB=state_size_bytes(model) / 1e6,
                         **{k: b[k] for k in ("latency_ms", "q1_ms", "q3_ms", "iqr_ms", "p95_ms")}))
        print(f"{m['name']:48s} params {rows[-1]['params']:>12,}  state {rows[-1]['state_MB']:8.2f} MB  "
              f"median {b['latency_ms']:8.2f} ms  IQR {b['iqr_ms']:.2f}", flush=True)
        del model

    env = dict(cpu=platform.processor() or platform.machine(), python=platform.python_version(),
               torch=torch.__version__, threads=1, batch_size=1,
               protocol="paper protocol: 20 fixed validation pairs, padded, 30 warm-up + 200 timed calls")
    try:
        env["cpu"] = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except (OSError, StopIteration):
        pass
    out = ROOT / "senior2_update" / "results" / "cost.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(environment=env, models=rows), indent=1))
    print("wrote", out.relative_to(ROOT))
    print("COST_JSON_BEGIN"); print(out.read_text()); print("COST_JSON_END")


if __name__ == "__main__":
    main()

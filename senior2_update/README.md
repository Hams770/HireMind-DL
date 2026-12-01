# Senior Project II update: raising Good Fit detection

This DL project's classifier (M0, BERT-Tiny, 256 tokens) is the fit classifier of the HireMind platform
([Hams770/Senior-2](https://github.com/Hams770/Senior-2)). Its weak point was the **Good Fit** class: on the test
split it found only 15% of Good Fit pairs. During Senior Project II the team improved it in steps, using this
repository's data, splits and training code. Every experiment, with its code and per-seed results, is in
[Senior-2/experiments](https://github.com/Hams770/Senior-2/tree/main/experiments); all tables are in
[RESULTS.md](https://github.com/Hams770/Senior-2/blob/main/experiments/RESULTS.md). This folder summarises the steps
that raised Good Fit detection. The paper's results above (256 tokens, test) are unchanged.

Same rules as the paper: frozen splits (train 4,993 / validation 1,162 / test 1,759), every choice on validation,
means over seeds, and the test split run once per finished model.

## The steps that helped

| Step | What changed | Validation (mean of seeds) | Folder in Senior-2/experiments |
|---|---|---|---|
| Start | M0, 256 tokens | acc 52.50, GF recall 16.96 (3 seeds) | 01 |
| 1. Longer input | 512 tokens (`../senior2_512`) | acc 54.33, GF recall 31.72 (3 seeds) | 02 |
| 2. Knowledge line | a skills-check line computed from the full texts, put before the job text | acc 56.79, GF recall 36.72 (8 seeds) | 04 |
| 3. Evidence selection | keep the sentences with job requirements and matching CV evidence instead of the head of each text (evidence kept 33% → 80%) | BERT-Tiny: GF recall 41.52, acc 56.30 (8 seeds) | 06 (B4) |
| 4. Larger encoder | DeBERTa-v3-small with knowledge + evidence, reviewed labels (D1) | **acc 57.23, GF recall 39.45, macro-F1 49.73, GF precision 48.55 (8 seeds)** | 07 |

Step 4 is the final model, adopted by the supervisor. It is the only setting that beats the knowledge model on
accuracy and Good Fit recall together without losing more than 2 points on any other metric. The gain is small next
to the variation between seeds.

## Test split (each model run once, after it was chosen)

| Model | Seed | Accuracy | Macro-F1 | GF recall | GF precision | Potential recall |
|---|---|---|---|---|---|---|
| M0, 256 tokens (this paper) | 42 | 46.33 | 37.89 | 15.07 | 19.94 | 28.38 |
| M0, 512 tokens | 42 | 48.04 | 41.33 | 34.28 | 32.91 | 21.85 |
| BERT-Tiny + knowledge, 512 | 42 | 49.29 | 43.21 | 39.08 | 35.24 | 23.42 |
| DeBERTa + knowledge + evidence, D1 (final) | 46 | 48.21 | 45.11 | 36.90 | 33.73 | 40.77 |

From the paper's model to the final model, Good Fit recall on test rose from 15.07% to 36.90% and macro-F1 from 37.89%
to 45.11%. The knowledge model and DeBERTa are close on test; DeBERTa is more balanced across the three classes.

## Cost (same protocol as the paper's CPU benchmark)

Measured together in one session on a GitHub machine (AMD EPYC 7763, 1 PyTorch thread, batch 1, the paper's 20 fixed
validation pairs padded to each model's length, 30 warm-up and 200 timed calls). Compare the rows with each other, not
with the paper's Colab CPU table. Latency is model-only: building the knowledge line and selecting evidence are not timed.

| Model | Parameters | Saved state | CPU median |
|---|---|---|---|
| M0, 256 tokens (this paper) | 4.4 M | 17.6 MB | 4.9 ms |
| M0, 512 tokens | 4.4 M | 17.6 MB | 10.8 ms |
| BERT-Tiny + knowledge, 512 | 4.4 M | 17.6 MB | 10.8 ms |
| DeBERTa-v3-small + knowledge + evidence | 141.9 M | 567.6 MB | 1,032.3 ms |

DeBERTa has 32 times the parameters of BERT-Tiny and is about 96 times slower per prediction on one CPU thread. An
earlier run of the same workflow on another GitHub machine gave 926 ms for DeBERTa, so absolute latency varies by about
10% between machines; the ratios do not change the conclusion. The platform keeps BERT-Tiny + knowledge as its fallback.

## In the paper

These results are Section 12 of the final paper ([`../assignment_4/HireMind_Final_Report.pdf`](../assignment_4/HireMind_Final_Report.pdf),
Tables 6 and 7), slide 14 of the presentation and the "Findings and limits" panel of the poster.

```sh
python senior2_update/verify_extension.py        # recomputes Tables 6-7 from the saved files and checks the paper (numpy only)
python senior2_update/cost/measure_cost.py       # re-measures the cost table (downloads the four checkpoints, ~10 min on CPU)
```

Saved evidence: [`results/extension_results.json`](results/extension_results.json) (test confusion matrices, validation
means, ablations and their source files in Senior-2) and [`results/cost.json`](results/cost.json). The cost workflow is
[`.github/workflows/senior2_cost.yml`](../.github/workflows/senior2_cost.yml).

## What did not help

Class weights, ordinal loss, BERT-Mini, longer training, a larger skill vocabulary, ensembles, classical models (TF-IDF
logistic regression and SVM, XGBoost, MiniLM), DistilBERT, and the M8 hybrid. Correcting 255 training labels after a
two-reviewer audit moved the class boundary for BERT-Tiny rather than improving it: the reviewers agreed on only 65.5%
of 400 pairs, so the Good Fit / Potential Fit boundary is ambiguous even for people.

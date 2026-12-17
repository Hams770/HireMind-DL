# Conference runs (IntelliSecAI 2027 revision)

All numbers in %, mean ± sample SD over the seeds listed. GF = Good Fit.

## Paper split (job-disjoint), test 1,759 pairs: test

| Model | Seeds | Accuracy | Macro-F1 | GF recall | GF precision | Potential recall | No Fit recall |
|---|---|---|---|---|---|---|---|
| Always No Fit | – | 48.72 | 21.84 | 0.00 | 0.00 | 0.00 | 100.00 |
| TF-IDF + logistic regression | – | 51.22 | 36.41 | 13.76 | 55.26 | 14.41 | 90.32 |
| M0 BERT-Tiny 256 (paper, GPU) | 42,43,44 | 45.33 ± 1.12 | 33.70 ± 3.92 | 16.16 ± 8.68 | 19.87 ± 5.82 | 15.54 ± 11.47 | 76.35 ± 3.86 |
| M1 BERT-Tiny 256 (paper, GPU) | 42,43,44 | 47.19 ± 0.82 | 31.88 ± 5.07 | 12.52 ± 9.25 | 18.97 ± 9.83 | 10.89 ± 8.57 | 84.52 ± 6.80 |
| M2 BERT-Tiny 256 (paper, GPU) | 42,43,44 | 47.60 ± 0.61 | 32.39 ± 5.23 | 12.81 ± 9.99 | 19.08 ± 10.67 | 11.86 ± 9.72 | 84.71 ± 7.76 |
| M0 BERT-Tiny 256, seeds 42-49 (42-44 paper GPU, 45-49 CPU) | 42,43,44,45,46,47,48,49 | 45.98 ± 1.13 | 35.74 ± 3.31 | 21.89 ± 12.01 | 23.11 ± 5.38 | 16.41 ± 6.72 | 74.17 ± 7.66 |
| M0 BERT-Tiny 512 | 42,43,44 | 48.51 ± 3.03 | 39.33 ± 5.07 | 23.29 ± 13.80 | 30.43 ± 10.25 | 22.75 ± 2.15 | 75.34 ± 6.06 |
| M0 BERT-Tiny 512 | 42,43,44,45,46,47,48,49 | 48.57 ± 1.68 | 40.64 ± 3.28 | 30.46 ± 14.90 | 32.17 ± 5.96 | 22.55 ± 3.54 | 71.73 ± 6.97 |
| BERT-Tiny + knowledge 512 | 42,43,44 | 49.33 ± 2.05 | 40.75 ± 4.99 | 30.13 ± 15.51 | 33.26 ± 4.73 | 21.02 ± 2.27 | 74.25 ± 6.31 |
| BERT-Tiny + knowledge 512 | 42,43,44,45,46,47,48,49 | 49.05 ± 2.15 | 41.59 ± 2.84 | 33.49 ± 10.75 | 33.26 ± 3.22 | 22.04 ± 3.48 | 71.37 ± 7.18 |
| BERT-Tiny + knowledge 512, INT8 | 42,43,44,45,46,47,48,49 | 48.82 ± 2.16 | 41.77 ± 3.03 | 33.43 ± 10.08 | 32.83 ± 3.45 | 23.31 ± 3.61 | 70.26 ± 5.86 |
| DeBERTa-v3-small + knowledge + evidence | 42,43,44 | 50.37 ± 1.23 | 45.76 ± 2.02 | 32.75 ± 8.87 | 34.28 ± 3.86 | 39.26 ± 6.33 | 65.54 ± 1.15 |
| DeBERTa-v3-small + knowledge + evidence | 42,43,44,45,46,47,48,49 | 49.90 ± 1.57 | 43.91 ± 4.38 | 31.09 ± 11.24 | 32.88 ± 3.40 | 34.68 ± 11.97 | 67.84 ± 8.69 |

## Paper split (job-disjoint), test 1,759 pairs: validation

| Model | Seeds | Accuracy | Macro-F1 | GF recall | GF precision | Potential recall | No Fit recall |
|---|---|---|---|---|---|---|---|
| Always No Fit | – | 49.83 | 22.17 | 0.00 | 0.00 | 0.00 | 100.00 |
| TF-IDF + logistic regression | – | 52.84 | 36.72 | 9.34 | 43.55 | 18.71 | 91.88 |
| M0 BERT-Tiny 512 | 42,43,44 | 54.16 ± 1.69 | 43.55 ± 1.47 | 22.61 ± 1.71 | 38.77 ± 4.78 | 26.64 ± 4.69 | 83.88 ± 3.80 |
| M0 BERT-Tiny 512 | 42,43,44,45,46,47,48,49 | 54.24 ± 2.31 | 44.83 ± 2.74 | 28.68 ± 9.81 | 37.67 ± 7.81 | 26.74 ± 4.19 | 80.96 ± 5.04 |
| BERT-Tiny + knowledge 512 | 42,43,44 | 56.71 ± 2.07 | 47.79 ± 4.98 | 33.10 ± 18.09 | 43.59 ± 8.59 | 30.39 ± 6.51 | 81.87 ± 4.19 |
| BERT-Tiny + knowledge 512 | 42,43,44,45,46,47,48,49 | 56.79 ± 1.17 | 48.61 ± 2.80 | 36.72 ± 11.28 | 43.68 ± 4.64 | 29.68 ± 4.54 | 80.57 ± 2.94 |
| BERT-Tiny + knowledge 512, INT8 | 42,43,44,45,46,47,48,49 | 56.52 ± 1.18 | 48.65 ± 2.74 | 36.38 ± 10.04 | 42.56 ± 5.10 | 30.74 ± 4.12 | 79.66 ± 2.61 |
| DeBERTa-v3-small + knowledge + evidence | 42,43,44 | 57.37 ± 2.17 | 51.36 ± 3.83 | 39.33 ± 10.21 | 48.31 ± 8.88 | 38.66 ± 7.77 | 75.88 ± 2.81 |
| DeBERTa-v3-small + knowledge + evidence | 42,43,44,45,46,47,48,49 | 57.19 ± 2.00 | 49.69 ± 4.29 | 39.40 ± 14.61 | 48.51 ± 4.87 | 32.57 ± 11.29 | 78.56 ± 5.13 |

## CV-disjoint split (item 12): test

| Model | Seeds | Accuracy | Macro-F1 | GF recall | GF precision | Potential recall | No Fit recall |
|---|---|---|---|---|---|---|---|
| Always No Fit | – | 51.06 | 22.54 | 0.00 | 0.00 | 0.00 | 100.00 |
| TF-IDF + logistic regression | – | 56.88 | 46.79 | 53.25 | 57.41 | 11.26 | 80.02 |
| Teacher BERT-base 256 | 42 | 61.64 | 59.49 | 65.50 | 56.47 | 47.12 | 66.54 |
| M0 BERT-Tiny 256 | 42,43,44 | 54.78 ± 1.55 | 49.79 ± 1.72 | 63.83 ± 12.06 | 48.82 ± 1.78 | 25.65 ± 9.03 | 63.97 ± 0.21 |
| M1 BERT-Tiny 256 distilled | 42,43,44 | 51.65 ± 1.72 | 39.14 ± 2.93 | 35.92 ± 23.15 | 43.28 ± 2.07 | 10.47 ± 6.28 | 78.64 ± 6.39 |
| M2 = M1 INT8 | 42,43,44 | 51.65 ± 2.27 | 39.67 ± 2.27 | 36.25 ± 21.08 | 43.05 ± 3.33 | 11.34 ± 6.69 | 78.06 ± 4.68 |
| BERT-Tiny + knowledge 512 | 42,43,44 | 55.11 ± 2.27 | 51.23 ± 1.72 | 67.67 ± 14.26 | 46.22 ± 1.46 | 31.59 ± 7.44 | 59.97 ± 3.32 |
| BERT-Tiny + knowledge 512, INT8 | 42,43,44 | 55.03 ± 1.95 | 51.39 ± 1.50 | 68.67 ± 14.92 | 45.97 ± 2.10 | 32.72 ± 7.55 | 58.78 ± 2.90 |

## CV-disjoint split (item 12): validation

| Model | Seeds | Accuracy | Macro-F1 | GF recall | GF precision | Potential recall | No Fit recall |
|---|---|---|---|---|---|---|---|
| Always No Fit | – | 47.98 | 21.61 | 0.00 | 0.00 | 0.00 | 100.00 |
| TF-IDF + logistic regression | – | 55.87 | 48.81 | 54.45 | 57.06 | 16.80 | 78.25 |
| Teacher BERT-base 256 | 42 | 69.05 | 67.65 | 84.10 | 60.94 | 51.42 | 70.82 |
| M0 BERT-Tiny 256 | 42,43,44 | 57.56 ± 1.06 | 53.19 ± 2.21 | 75.83 ± 13.49 | 50.43 ± 3.14 | 26.27 ± 10.29 | 65.19 ± 1.11 |
| M1 BERT-Tiny 256 distilled | 42,43,44 | 52.12 ± 1.47 | 43.05 ± 1.00 | 45.82 ± 23.88 | 44.85 ± 3.95 | 14.81 ± 8.49 | 76.11 ± 5.54 |
| M2 = M1 INT8 | 42,43,44 | 51.80 ± 1.63 | 42.99 ± 0.93 | 46.18 ± 21.23 | 44.12 ± 4.12 | 14.90 ± 9.11 | 75.20 ± 3.82 |
| BERT-Tiny + knowledge 512 | 42,43,44 | 56.58 ± 0.84 | 51.93 ± 0.95 | 68.82 ± 14.48 | 48.36 ± 0.55 | 25.75 ± 6.64 | 67.14 ± 3.25 |
| BERT-Tiny + knowledge 512, INT8 | 42,43,44 | 56.74 ± 0.70 | 52.23 ± 0.55 | 70.62 ± 13.58 | 48.18 ± 0.81 | 26.18 ± 7.08 | 66.29 ± 2.98 |

## CV-disjoint split

```json
{"train": 4859, "validation": 1457, "test": 1598}
{"cv_group_overlap": 0, "cv_overlap_train_test": 0, "cv_overlap_train_validation": 0, "job_overlap_train_test": 317, "test_jobs": 323, "pair_overlap": 0, "near_duplicate_cv_pairs": 23}
```

## Full pipeline cost (1 CPU thread, batch 1, median ms per pair)

| Model | Size MB | Input building | Tokenization | Model only | Full pipeline | Peak process MiB |
|---|---|---|---|---|---|---|
| deberta_fp32 | 567.63 | 18.89 | 0.75 | 847.83 | 881.38 | 1695 |
| knowledge_fp32 | 17.56 | 8.19 | 3.16 | 8.19 | 19.57 | 1336 |
| knowledge_int8 | 4.67 | 7.96 | 3.03 | 5.16 | 17.25 | 1348 |
| m0_fp32 | 17.56 | 0.00 | 4.62 | 3.05 | 8.80 | 1665 |

## Name substitution (test, only the name changes)

| Model | Decisions changed by any name | Mean pairwise change | GF share women − men | GF share by group |
|---|---|---|---|---|
| deberta | 3.81% (67) | 1.74% | -0.25 | Arabic 28.43, Black-associated 28.45, White-associated 28.77 |
| knowledge | 9.95% (175) | 4.83% | +0.25 | Arabic 29.05, Black-associated 28.94, White-associated 28.11 |
| m0 | 13.53% (238) | 6.31% | -0.76 | Arabic 16.06, Black-associated 19.36, White-associated 19.50 |

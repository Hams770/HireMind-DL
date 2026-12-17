# Conference runs (IntelliSecAI 2027 revision)

All numbers in %, mean ± sample SD over the seeds listed. GF = Good Fit.

## Paper split (job-disjoint), test 1,759 pairs: test

| Model | Seeds | Accuracy | Macro-F1 | GF recall | GF precision | Potential recall | No Fit recall |
|---|---|---|---|---|---|---|---|
| M0 BERT-Tiny 256 (paper, GPU) | 42,43,44 | 45.33 ± 1.12 | 33.70 ± 3.92 | 16.16 ± 8.68 | 19.87 ± 5.82 | 15.54 ± 11.47 | 76.35 ± 3.86 |
| M1 BERT-Tiny 256 (paper, GPU) | 42,43,44 | 47.19 ± 0.82 | 31.88 ± 5.07 | 12.52 ± 9.25 | 18.97 ± 9.83 | 10.89 ± 8.57 | 84.52 ± 6.80 |
| M2 BERT-Tiny 256 (paper, GPU) | 42,43,44 | 47.60 ± 0.61 | 32.39 ± 5.23 | 12.81 ± 9.99 | 19.08 ± 10.67 | 11.86 ± 9.72 | 84.71 ± 7.76 |
| M0 BERT-Tiny 256, seeds 42-49 (42-44 paper GPU, 45-49 CPU) | 42,43,44 | 45.33 ± 1.12 | 33.70 ± 3.92 | 16.16 ± 8.68 | 19.87 ± 5.82 | 15.54 ± 11.47 | 76.35 ± 3.86 |

## Paper split (job-disjoint), test 1,759 pairs: validation

| Model | Seeds | Accuracy | Macro-F1 | GF recall | GF precision | Potential recall | No Fit recall |
|---|---|---|---|---|---|---|---|

## CV-disjoint split (item 12): test

| Model | Seeds | Accuracy | Macro-F1 | GF recall | GF precision | Potential recall | No Fit recall |
|---|---|---|---|---|---|---|---|
| Teacher BERT-base 256 | 42 | 26.27 | 13.87 | 0.00 | 0.00 | 100.00 | 0.00 |
| M0 BERT-Tiny 256 | 42 | 50.69 | 22.43 | 0.00 | 0.00 | 0.00 | 100.00 |
| M1 BERT-Tiny 256 distilled | 42 | 26.27 | 13.87 | 0.00 | 0.00 | 100.00 | 0.00 |
| M2 = M1 INT8 | 42 | 26.27 | 13.87 | 0.00 | 0.00 | 100.00 | 0.00 |
| BERT-Tiny + knowledge 512 | 42 | 50.69 | 22.43 | 0.00 | 0.00 | 0.00 | 100.00 |
| BERT-Tiny + knowledge 512, INT8 | 42 | 50.69 | 22.43 | 0.00 | 0.00 | 0.00 | 100.00 |

## CV-disjoint split (item 12): validation

| Model | Seeds | Accuracy | Macro-F1 | GF recall | GF precision | Potential recall | No Fit recall |
|---|---|---|---|---|---|---|---|
| Teacher BERT-base 256 | 42 | 24.71 | 13.21 | 0.00 | 0.00 | 100.00 | 0.00 |
| M0 BERT-Tiny 256 | 42 | 50.00 | 22.22 | 0.00 | 0.00 | 0.00 | 100.00 |
| M1 BERT-Tiny 256 distilled | 42 | 24.71 | 13.21 | 0.00 | 0.00 | 100.00 | 0.00 |
| M2 = M1 INT8 | 42 | 24.71 | 13.21 | 0.00 | 0.00 | 100.00 | 0.00 |
| BERT-Tiny + knowledge 512 | 42 | 50.00 | 22.22 | 0.00 | 0.00 | 0.00 | 100.00 |
| BERT-Tiny + knowledge 512, INT8 | 42 | 50.00 | 22.22 | 0.00 | 0.00 | 0.00 | 100.00 |

## CV-disjoint split

```json
{"train": 705, "validation": 174, "test": 217}
{"cv_group_overlap": 0, "cv_overlap_train_test": 0, "cv_overlap_train_validation": 0, "job_overlap_train_test": 59, "test_jobs": 59, "pair_overlap": 0, "near_duplicate_cv_pairs": 0}
```


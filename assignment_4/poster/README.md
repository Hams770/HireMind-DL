# Poster (CS4085 Part 4)

`../HireMind_A1_Poster.pdf` (A1 portrait) is built on the course template with `build_poster.py`:

```sh
python build_poster.py CS4085_Research_Poster_Template_A1.pptx ../HireMind_A1_Poster.pptx .
```

| Asset | Content | Source of the numbers |
|---|---|---|
| `intro.png` | Truncation (256 of a median 1,563 tokens) and class counts of the 7,914 pairs | `../../splits/splits.csv`, `../../assignment_2/results/dataset_stats.json` |
| `arch.png` (`arch.tex`) | M2 architecture, same blocks as Figure 1 of the report | report Section 4 |
| `results.png` | Confusion matrix of M2 seed 44 and Good Fit recall per seed | `../results/confusions.json`, `../results/per_seed.csv` |
| `app.png` | The classifier in the HireMind app (fictional demo CV) | Senior-2 `docs/screenshots/data_analyst/07_fit_detail.png` |
| `qr_github.png` | QR code to this repository | |

The video QR code is added when the demo link is ready. Every number on the poster matches the report.

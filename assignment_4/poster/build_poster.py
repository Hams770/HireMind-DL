"""Fill the CS4085 A1 poster template with the HireMind results (image-heavy, DL focus)."""
import copy
import sys

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Emu, Inches

TEMPLATE, OUT, A = sys.argv[1], sys.argv[2], sys.argv[3]   # A = assets folder
p = Presentation(TEMPLATE)
s = p.slides[0]
S = {sh.shape_id: sh for sh in s.shapes}


def runs(sid, paras):
    tf = S[sid].text_frame
    ps = tf.paragraphs
    for i, texts in enumerate(paras):
        if i >= len(ps):
            ps[-1]._p.addnext(copy.deepcopy(ps[-1]._p))
            ps = tf.paragraphs
        para = ps[i]
        rs = para.runs
        for j, t in enumerate(texts):
            if j >= len(rs):
                rs[-1]._r.addnext(copy.deepcopy(rs[-1]._r))
                rs = para.runs
            rs[j].text = t
        for r in rs[len(texts):]:
            r._r.getparent().remove(r._r)
    for para in tf.paragraphs[len(paras):]:
        para._p.getparent().remove(para._p)


def color(sid, para_idx, hexcol):
    for r in S[sid].text_frame.paragraphs[para_idx].runs:
        r.font.color.rgb = RGBColor.from_string(hexcol)


def picture(frame_id, text_id, path, pad=0.08):
    """Place an image inside the frame shape (contain), and remove the placeholder text."""
    fr = S[frame_id]
    if text_id:
        S[text_id]._element.getparent().remove(S[text_id]._element)
    w, h = Image.open(path).size
    bw, bh = fr.width - 2 * Inches(pad), fr.height - 2 * Inches(pad)
    scale = min(bw / w, bh / h)
    pw, ph = int(w * scale), int(h * scale)
    pic = s.shapes.add_picture(path, fr.left + (fr.width - pw) // 2, fr.top + (fr.height - ph) // 2, pw, ph)
    return pic


# Title block
runs(10, [["HireMind: ", "Can a Tiny Compressed Model Spot Good-Fit Candidates?"]])
runs(11, [["Rawan Khojah, Hams Aljohani · Group [X]"]])
runs(12, [["Supervised by ", "Dr Naila Marir", " · Effat College of Engineering"]])
picture(6, 7, f"{A}/logo.png", pad=0.12)
picture(13, 14, f"{A}/qr_github.png", pad=0.04)
runs(17, [["video QR"], ["added with the link"]])

# Introduction
runs(22, [["A CPU-sized model could flag ", "Good Fit CVs", " for recruiters."],
          ["Papers rarely show ", "which class a tiny model misses", "."]])
picture(23, 24, f"{A}/intro.png")
runs(25, [["Fig. 1 · The model reads 256 of about 1,563 tokens; Good Fit is the hard class"]])
runs(28, [["Research question: ",
           "Can distillation improve macro-F1 on CV–job fit while quantization keeps the model small?"]])

# Methodology
runs(35, [["7,914 pairs"]])
runs(40, [["256 tokens"]])
runs(50, [["F1 · MB · ms"]])
runs(55, [["HireMind app"]])
runs(58, [["M0 · Baseline"], ["BERT-Tiny, 4.4M params"]])
runs(60, [["M1 · Reference"], ["distilled from BERT-base"]])
runs(62, [["M2 · Ours"], ["8-bit quantized M1"]])
picture(63, 64, f"{A}/arch.png", pad=0.1)
runs(65, [["Fig. 2 · M2 architecture: the distilled student, quantized after training (Figure 1 of the report)"]])
runs(66, [["Data: 7,914 pairs, 3 classes, job-disjoint split 4,993 / 1,162 / 1,759 · Training: AdamW, lr 1e-4 (M0) "
           "and 5e-5 (M1), 3 epochs · Hardware: T4 GPU, Xeon CPU · mean ± SD over 3 seeds"]])

# Results
runs(70, [["Main result: ", "M0 has the best test macro-F1 (33.7); M2 is within 1 point of M1."],
          ["Cost: ", "M2 is 73% smaller (4.7 MB) but slower (6.3 vs 5.6 ms)."]])
f1 = {75: 33.70, 79: 31.88, 83: 32.39}
bars = {75: 77, 79: 81, 83: 85}
for tid, v in f1.items():
    runs(tid, [[f"{v:.1f}"]])
    track = S[bars[tid] - 1]
    S[bars[tid]].width = int(track.width * v / 35.0)
runs(86, [["Test macro-F1 (%), mean of 3 seeds; bars 0–35."]])
runs(92, [["Distillation +1 F1"], ["Not supported"]])
color(92, 1, "BE185D")
runs(95, [["Small M2, ≤ 1 F1 loss"], ["Partly supported"]])
runs(97, [["Ablation: ", "embeddings give most of the saving (16.3 → 5.9 MB)"]])
runs(101, [["17.6", " → ", "4.7"]])
runs(102, [["MB model size, M0 to M2"]])
runs(104, [["4.4M"], ["params"]])
runs(106, [["6.3 ms"], ["latency"]])
picture(107, 108, f"{A}/results.png", pad=0.04)
runs(109, [["Fig. 4 · Error analysis on test: M2 finds 7 of 458 Good Fit pairs at seed 44; recall varies widely by seed"]])

# Innovation
runs(115, [["Paired M0 / M1 / M2 study"], ["3 seeds, hypotheses fixed before test"]])
runs(118, [["Job-disjoint split"], ["7,914 pairs, no job in two splits"]])
runs(121, [["4.7 MB model"], ["73% smaller; ablation shows where"]])
runs(124, [["Advisory, HR decides"], ["extension: Good Fit 15% → 37%"]])
picture(125, 126, f"{A}/app.png", pad=0.06)
runs(127, [["Fig. 3 · The classifier in the HireMind app, as evidence for HR (demo CV)"]])

# Conclusion
runs(131, [["Main message: ", "4.7 MB is enough, but no better at finding Good Fit."]])
runs(134, [["H1 · Not supported"], ["Distillation: −1.82 macro-F1 vs M0"]])
runs(137, [["H2 · Partly supported"], ["73% smaller, +0.51 F1 vs M1, but slower"]])
runs(140, [["Key strength"], ["Storage: 4.7 MB, runs on any CPU"]])
runs(143, [["Limitation"], ["Good Fit recall 1.5% at one seed"]])
runs(146, [["CORE TAKEAWAY"], ["Better input, not a smaller or bigger model, raised Good Fit recall from 15% to 37%."]])

# Future work and references
runs(152, [["New test cohort"], ["unseen candidates, not only unseen jobs"]])
runs(155, [["Quantize the improved model"], ["BERT-Tiny + knowledge line, then profile CPU latency"]])
runs(158, [["[1] Hinton et al. (2015). Distilling the Knowledge in a Neural Network. arXiv."],
           ["[2] Zafrir et al. (2019). Q8BERT: Quantized 8Bit BERT. EMC² Workshop, NeurIPS."],
           ["[3] Turc et al. (2019). Well-Read Students Learn Better. arXiv."]])
runs(160, [["CS 4085 Deep Learning · Final Project Poster · Group [X]"]])

p.save(OUT)
print("saved", OUT)

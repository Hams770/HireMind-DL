"""Update the course poster so its numbers match the conference paper (instructor item 20).

    python conference/poster/update_poster.py   -> conference/poster/HireMind_Poster_updated.pptx

Reads the same macros as the paper (conference/paper/numbers.tex, written by make_numbers.py).
The original poster in assignment_4/ is left unchanged.
"""
import copy
import re
from pathlib import Path

from pptx import Presentation

DL = Path(__file__).resolve().parents[2]
N = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", (DL / "conference/paper/numbers.tex").read_text()))
assert not [k for k, v in N.items() if "??" in v and k in ("KnThreeF", "KnThreeGF", "TfTestF", "MajAcc", "MajF")], "results missing"
p = Presentation(DL / "assignment_4/HireMind_A1_Poster.pptx")
S = {sh.shape_id: sh for sh in p.slides[0].shapes}


def runs(sid, paras):
    """Replace a text box's paragraphs/runs while keeping the existing run formatting."""
    tf = S[sid].text_frame
    ps = tf.paragraphs
    for i, texts in enumerate(paras):
        if i >= len(ps):
            ps[-1]._p.addnext(copy.deepcopy(ps[-1]._p))
            ps = tf.paragraphs
        rs = ps[i].runs
        for j, t in enumerate(texts):
            if j >= len(rs):
                rs[-1]._r.addnext(copy.deepcopy(rs[-1]._r))
                rs = ps[i].runs
            rs[j].text = t
        for r in rs[len(texts):]:
            r._r.getparent().remove(r._r)
    for para in tf.paragraphs[len(paras):]:
        para._p.getparent().remove(para._p)


r1 = lambda k: f"{float(N[k]):.1f}"  # noqa: E731
runs(70, [["Main result: ", f"TF-IDF ({r1('TfTestF')} macro-F1) beats M0 ({r1('MZeroF')}); always No Fit has "
                          f"{r1('MajAcc')}% accuracy but {r1('MajF')} macro-F1."],
          ["Cost: ", "M2 is 73% smaller (4.7 MB) but slower at 256 tokens (6.3 vs 5.6 ms)."]])
runs(86, [["Test macro-F1 (%), seeds 42–44."]])
runs(124, [["Advisory, HR decides"], [f"Good Fit recall {float(N['MZeroGF']):.0f}% → {float(N['KnThreeGF']):.0f}%"]])
runs(143, [["Limitation"], [f"noisy labels; a name changes {N['FairKnowledgeAny']}–{N['FairMZeroAny']}% of decisions"]])
runs(146, [["CORE TAKEAWAY"], [f"Knowledge line: BERT-Tiny {r1('MZeroF')} → {r1('KnThreeF')} macro-F1, ~{N['SpeedFullQ']}× faster than DeBERTa."]])
runs(152, [["Unseen candidates"], ["CV-disjoint split: all models score higher; new jobs are the hard part"]])
runs(155, [["Quantized improved model"], [f"{N['KnQSize']} MB, {N['KnQFullMs']} ms full pipeline, no macro-F1 loss"]])
out = DL / "conference/poster/HireMind_Poster_updated.pptx"
p.save(out)
print("saved", out)

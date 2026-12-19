"""Copy conference/paper/readme_results.md between the markers in README.md (item 20)."""
from pathlib import Path
DL = Path(__file__).resolve().parents[2]
r = (DL / "README.md").read_text()
a, b = "<!-- conference-results:start -->", "<!-- conference-results:end -->"
body = (DL / "conference/paper/readme_results.md").read_text()
(DL / "README.md").write_text(r[:r.index(a) + len(a)] + "\n" + body + r[r.index(b):])

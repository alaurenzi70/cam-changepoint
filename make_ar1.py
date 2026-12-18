"""AR(1) robustness check cited in Section 5 (results_extra/ar1.csv) -> paper_outputs/tables/ar1.tex."""
import os, pandas as pd
os.makedirs("paper_outputs/tables", exist_ok=True)
NAME = {"CAM-4": "CAM", "CAM": "CAM-2", "B&R mixture": "BR-mix", "cpm-Lepage": "Lep.", "cpm-CvM": "CvM", "OKC": "OKC"}
M = ["CAM", "CAM-2", "BR-mix", "Lep.", "CvM", "OKC"]
a = pd.read_csv("results_extra/ar1.csv"); a["method"] = a.method.map(NAME)
p = a.pivot_table(index="phi", columns="method", values="ratio_to_target")[M]
lines = [f"{phi:.1f} & " + " & ".join(f"{v:.2f}" for v in row.values) + r" \\" for phi, row in p.iterrows()]
open("paper_outputs/tables/ar1.tex", "w").write("\n".join(lines) + "\n")
print(p.round(2))

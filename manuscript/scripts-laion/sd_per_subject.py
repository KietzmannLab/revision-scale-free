from pathlib import Path

import numpy as np
import pandas as pd

SUBJECTS = ["sub-01", "sub-03", "sub-05", "sub-06", "sub-07"]
RANK_LABELS = {0: "1-10", 1: "11-50", 2: "51-100"}
FIGURES_HOME = Path.cwd().parent / "figures-laion"

df = pd.read_csv(FIGURES_HOME / "cross_correlations_laion.csv")

summary = (
    df.groupby(["reference", "subject", "alignment", "range"])["correlation"]
    .agg(mean="mean", sd="std", n="count")
    .reset_index()
)
summary["t"] = summary["mean"] / (summary["sd"] / np.sqrt(summary["n"] - 1))
summary["reliable"] = summary["t"] > 3
summary["subject"] = summary["subject"].map(dict(enumerate(SUBJECTS)))
summary["ranks"] = summary["range"].map(RANK_LABELS)
summary = summary.drop(columns="range")[
    ["reference", "subject", "alignment", "ranks", "mean", "sd", "t", "n", "reliable"]
].round(3)

summary.to_csv(FIGURES_HOME / "cross_correlations_laion_summary.csv", index=False)
print(summary[summary["reference"] == "sub-01"].to_string(index=False))
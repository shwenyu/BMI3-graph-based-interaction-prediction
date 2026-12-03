"""Summarize each protocol across matched random seeds. Run in the bundle root."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean, stdev

root = Path("tables")
with (root/"per_run.csv").open() as stream:
    runs = list(csv.DictReader(stream))
measures = ["ap","auroc","drug_p10","drug_r10","precision@10","recall@10","prep_ms","score_ms"]
groups = defaultdict(list)
for row in runs:
    groups[tuple(row[k] for k in ("group","mode","fraction","method"))].append(row)

summary = []
for key, rows in groups.items():
    assert len(rows) == 5 and len({r["seed"] for r in rows}) == 5
    out = dict(zip(("group","mode","fraction","method"),key))
    for m in measures:
        values = [float(r[m]) for r in rows]
        out[m+"_mean"] = mean(values)
        out[m+"_sd"] = stdev(values)
    summary.append(out)
with (root/"summary.csv").open("w",newline="") as stream:
    writer = csv.DictWriter(stream,fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)

paired = []
match = {(r["group"],r["seed"],r["method"]):r for r in runs
         if r["mode"] == "edge" and r["fraction"] == "0.1"}
for family in ("e","ic","gpcr","nr"):
    for model,comparator in (("fusion","dti_diffusion"),("fusion","equal_fusion"),
                             ("fusion","drug_only"),("fusion","protein_only"),("equal_k5","equal_all")):
        for metric in ("ap","drug_p10","drug_r10","auroc"):
            deltas = [float(match[family,str(seed),model][metric])-
                      float(match[family,str(seed),comparator][metric]) for seed in range(42,47)]
            paired.append(dict(group=family,model=model,comparator=comparator,metric=metric,
                mean_difference=mean(deltas),sd_difference=stdev(deltas),
                wins=sum(x>1e-12 for x in deltas),ties=sum(abs(x)<=1e-12 for x in deltas),
                losses=sum(x< -1e-12 for x in deltas)))
with (root/"paired_comparisons.csv").open("w",newline="") as stream:
    writer = csv.DictWriter(stream,fieldnames=list(paired[0]))
    writer.writeheader()
    writer.writerows(paired)

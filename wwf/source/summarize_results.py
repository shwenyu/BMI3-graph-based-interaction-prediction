"""Aggregate independent repetitions without mixing experimental protocols."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


GROUP_FIELDS = (
    "dataset", "mode", "test_fraction", "validation_fraction", "restore_validation",
    "top_n", "method", "implementation", "protocol_hash", "input_digest", "code_digest",
)
MEASURES = (
    "ap", "auroc", "macro_top_precision", "macro_top_recall", "score_seconds",
    "evaluation_seconds", "score_peak_traced_mib", "tuning_seconds",
)


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError("Cannot write an empty result table")
    keys = list(dict.fromkeys(key for row in rows for key in row))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, extra_group_fields=(), measures=MEASURES):
    fields = (*GROUP_FIELDS, *extra_group_fields)
    groups = defaultdict(list)
    for row in rows:
        missing = [field for field in (*fields, "seed") if field not in row]
        if missing:
            raise ValueError(f"Missing protocol fields: {missing}")
        groups[tuple(str(row[field]) for field in fields)].append(row)
    output = []
    for key, repetitions in sorted(groups.items()):
        seeds = [str(row["seed"]) for row in repetitions]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"Duplicate seed in the same experimental condition: {key}")
        result = dict(zip(fields, key))
        result.update(repetitions=len(repetitions), seeds=";".join(sorted(seeds)))
        for measure in measures:
            values = [float(r[measure]) for r in repetitions if r.get(measure) not in (None, "")]
            if values and not np.isfinite(values).all():
                raise ValueError(f"Nonfinite values in {measure}")
            result[measure + "_n"] = len(values)
            result[measure + "_mean"] = float(np.mean(values)) if values else None
            # Sample standard deviation needs two independent repetitions.
            result[measure + "_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        output.append(result)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True,
                        help="One or more metrics.csv files")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [row for path in args.inputs for row in read_csv(path)]
    write_csv(args.output, summarize(rows))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()

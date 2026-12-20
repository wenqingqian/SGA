#!/usr/bin/env python3
"""Print per-model six-ratio geomeans from a judge report."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("judge", type=Path)
    args = parser.parse_args()
    doc = json.loads(args.judge.read_text())
    print(f"validation={doc['status']} selection={doc['pipeline_discovery']['status']}")
    for run in doc["runs"]:
        for cell in run["analysis"]["candidates"]:
            if cell["arm_id"] == "s1":
                continue
            gm = cell["six_ratio_geomean"]
            gm_text = "n/a" if gm is None else f"{gm:.6f}"
            print(f"{run['model']:6s} {cell['emission']:9s} "
                  f"{cell['arm_id']:18s} ratio={gm_text} "
                  f"eligible={cell.get('selection_eligible', True)}")


if __name__ == "__main__":
    main()

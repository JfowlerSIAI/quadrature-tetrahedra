"""Summarize stiffness-rule verifications (stiffness_verify.py --out files) with the p6_dispersion
cost score, score = unknowns_per_cell * sqrt(Bloch lambda_max) * e(kh=3)^(2/p), and the ratio of
each rule's score to exact integration.

  python src/stiffness_summary.py results/stiffness/verify_*.json
"""

import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fem_test import load_element
from p6_dispersion import bloch_ops


def main():
    rows = {}
    for path in sys.argv[1:]:
        for r in json.load(open(path)):
            if "bloch_lambda_max" not in r:
                continue
            rows.setdefault(r["element"], {})[r["rule"]] = r
    out = []
    for el, rules in rows.items():
        e, space, X, W = load_element(os.path.join("results", "elements", el + ".json"))
        _, n = bloch_ops(X, W, np.zeros((3, 3, len(W), len(W))))
        p = e["degree"]
        base = None
        for name, r in sorted(rules.items(), key=lambda kv: kv[0] != "exact"):
            s = n * np.sqrt(r["bloch_lambda_max"]) * r["disp_err_k3"] ** (2 / p)
            if name == "exact":
                base = r
            row = {"element": el, "rule": name, "points": r.get("points"), "unknowns_per_cell": n,
                   "bloch_lambda_max": r["bloch_lambda_max"], "disp_err_k3": r["disp_err_k3"], "score": float(s)}
            if base is not None and name != "exact":
                row["dt_ratio"] = float(np.sqrt(base["bloch_lambda_max"] / r["bloch_lambda_max"]))
                row["err_ratio"] = float(r["disp_err_k3"] / base["disp_err_k3"])
                bs = n * np.sqrt(base["bloch_lambda_max"]) * base["disp_err_k3"] ** (2 / p)
                row["score_ratio"] = float(s / bs)
            out.append(row)
            print(f"{el:9s} {name:24s} {str(r.get('points', '-')):>4s}  lmax {r['bloch_lambda_max']:9.0f}  "
                  f"e3 {r['disp_err_k3']:.2e}  score {s:8.0f}"
                  + (f"  dt x{row['dt_ratio']:.2f} err x{row['err_ratio']:.2f} score x{row['score_ratio']:.2f}"
                     if "score_ratio" in row else ""))
    json.dump(out, open(os.path.join("results", "stiffness", "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

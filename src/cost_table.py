"""Cost at equal accuracy from cost_compare.py result files.

Groups rows by (element, stiffness rule), sorts by N, and interpolates log cost against log error
piecewise linearly between measured meshes. Outside the measured range it extrapolates from the
two nearest meshes, and marks the value with *. The maximum error over 11 modes is not monotone
in N for every element; a non-monotone step is skipped.

usage (from src/): cost_table.py FILE.json [FILE.json ...] [--errors 1e-4,1e-5,...] [--markdown]
"""
import argparse
import json
import os

import numpy as np


def curves(files):
    groups = {}
    for f in files:
        for r in json.load(open(f)):
            rule = r.get("rule", "exact")
            key = r["element"] + ("" if rule == "exact" else " + " + rule.replace(".json", ""))
            groups.setdefault(key, {})[r["N"]] = (r["rel_error"], r["cost"])
    out = {}
    for k, d in groups.items():
        pts = [d[N] for N in sorted(d)]
        mono = [pts[0]]
        for e, c in pts[1:]:
            if e < mono[-1][0]:
                mono.append((e, c))
        out[k] = (np.log([p[0] for p in mono]), np.log([p[1] for p in mono]), sorted(d))
    return out


def cost_at(le, lc, err):
    x = np.log(err)
    if len(le) < 2:
        return np.nan, True
    if x > le[0]:
        i, ext = 0, True
    elif x < le[-1]:
        i, ext = len(le) - 2, True
    else:
        i, ext = max(j for j in range(len(le) - 1) if le[j] >= x), False
    t = (x - le[i]) / (le[i + 1] - le[i])
    return float(np.exp(lc[i] + t * (lc[i + 1] - lc[i]))), ext


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--errors", default="1e-4,1e-5,5e-6,1e-6,5e-7,2e-7,1e-7,5e-8,2e-8,1e-8")
    ap.add_argument("--out")
    a = ap.parse_args()
    errs = [float(x) for x in a.errors.split(",")]
    cv = curves(a.files)
    names = list(cv)
    print("| Error | " + " | ".join(names) + " |")
    print("|---|" + "---:|" * len(names))
    table = {}
    for e in errs:
        cells = []
        for n in names:
            c, ext = cost_at(cv[n][0], cv[n][1], e)
            table.setdefault(n, {})[str(e)] = [c, ext]
            cells.append(f"{c:.2g}{'*' if ext else ''}")
        print(f"| {e:g} | " + " | ".join(cells) + " |")
    if a.out:
        json.dump({"curves": {n: {"N": cv[n][2]} for n in names}, "cost": table}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

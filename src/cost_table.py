"""Cost at equal accuracy from cost_compare.py result files.

Groups rows by (element, stiffness rule), sorts by N, and interpolates log cost against log error
piecewise linearly between measured meshes. Outside the measured range it extrapolates from the
two nearest meshes, and marks the value with *. The maximum error over 11 modes is not monotone
in N for every element; a non-monotone step is skipped.

--matvec quad: rows with a stiffness rule are re-costed for a matrix-free quadrature matvec. Per element and
step it evaluates the 3 gradient components of u at the nq points (3 nq n multiply-adds), scales by the
weights and the 3x3 geometry, and applies the transpose (3 nq n): 6 nq n instead of the n^2 of a stored
element matrix, so cost_quad = cost_dense * 6 nq / n. Rows with exact stiffness keep n^2 (there the stored
element matrix is the only option). The stored-matrix model ("dense", default) is the cheaper one whenever
6 nq > n, which holds for every rule here; "quad" is the memory-light alternative (no n^2 per element).

usage (from src/): cost_table.py FILE.json [FILE.json ...] [--errors 1e-4,1e-5,...] [--matvec dense|quad]
"""
import argparse
import json
import os

import numpy as np


ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def rule_points(name):
    """Point count of a stiffness rule by file basename (results/stiffness, its subfolders)."""
    for d, _, fs in os.walk(os.path.join(ROOT, "stiffness")):
        if name in fs:
            r = json.load(open(os.path.join(d, name)))
            return len(r["weights_volume1"]) if "weights_volume1" in r else len(r["weights"])
    raise FileNotFoundError(name)


def curves(files, matvec="dense"):
    groups = {}
    for f in files:
        for r in json.load(open(f)):
            rule = r.get("rule", "exact")
            key = r["element"] + ("" if rule == "exact" else " + " + rule.replace(".json", ""))
            cost = r["cost"]
            if matvec == "quad" and rule != "exact":
                n = round((r["work_per_step"] / (6 * r["N"] ** 3)) ** 0.5)
                cost *= 6 * rule_points(rule) / n
            groups.setdefault(key, {})[r["N"]] = (r["rel_error"], cost)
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
    ap.add_argument("--matvec", choices=["dense", "quad"], default="dense")
    ap.add_argument("--out")
    a = ap.parse_args()
    errs = [float(x) for x in a.errors.split(",")]
    cv = curves(a.files, a.matvec)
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
        json.dump({"matvec": a.matvec, "curves": {n: {"N": cv[n][2]} for n in names}, "cost": table}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

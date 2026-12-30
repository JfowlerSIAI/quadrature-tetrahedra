"""Independent quadrature-exactness check of the recorded elements.

Standing assignment #1 asks for the elements to be re-validated "without trusting the
repo's own element files" and its proofs re-run rather than taken on faith. This script
does not use the certificates that certificate_recheck.py re-runs: it does not run
certify.py / certify_uni.py at all, and does not rely on their Krawczyk / Vandermonde
machinery. It does take the space and the exact integrals from mlcore. It checks the defining property of a mass-lumped element directly --
that the node/weight set is a quadrature rule that integrates the element space U exactly,
and (the "new" criterion, Geevers 2018) the product space U·P_{p-2}.

For each results/elements/*-hiprec.json it rebuilds the space from the header, reconstructs
the full node set and weights from the stored high-precision parameters, and evaluates the
quadrature sums in exact rational arithmetic (the parameters are 60- to 70-digit decimals, read as
exact Fractions). Every monomial of U, and every monomial of U·P_{p-2}, is compared against
its exact simplex integral. A genuine element is exact to input precision, so the reported
residual is a direct measure of how well the stored point solves the exactness equations.
That is strong evidence, not a proof that an exact solution is nearby; the proof is certify.py.

    python src/quadrature_exactness.py [--select ML5n115,ML6n272]
"""

import argparse
import glob
import json
import os
import sys
from fractions import Fraction
from itertools import permutations

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlcore import (Space, generators_from_spec, simplex_integral, orbit_types, monomials)
from mlsearch import parse_partitions


def reconstruct_nodes_exact(hp, orbits):
    """Full node list (barycentric tuples) and per-node weights, from the stored
    high-precision orbit representatives.

    Each representative is a 60- to 70-digit barycentric point; the orbit is every distinct
    permutation of it (the orbit's defining symmetry). Keeping coordinates as exact
    Fractions of the stored decimals makes the quadrature sums exact to input precision,
    with no float b/A round-off."""
    pts, wts = [], []
    reps = hp["orbit_representatives_barycentric"]
    for orbit, rep_strs, w in zip(orbits, reps, hp["weights_per_node"]):
        rep = tuple(Fraction(x) for x in rep_strs)
        for p in sorted(set(permutations(rep))):
            pts.append(p)
            wts.append(Fraction(w))
    return pts, wts


def quad_error(gamma, pts, wts, d):
    """Exact (Fraction) quadrature residual for monomial x^gamma vs its simplex integral."""
    s = Fraction(0)
    for p, w in zip(pts, wts):
        term = w
        for i in range(d + 1):
            if gamma[i]:
                term *= p[i] ** gamma[i]
        s += term
    exact = simplex_integral(gamma, d)
    return s - exact, exact


def max_abs(rows):
    return max((abs(e) for e, _ in rows), default=Fraction(0))


def check_element(hp_path):
    el = os.path.basename(hp_path)[: -len("-hiprec.json")]
    hp = json.load(open(hp_path, encoding="utf-8"))
    src = hp.get("source", "")
    d, p, pm, extras = _read_header(src)
    space = Space(d, pm=tuple(pm)) if pm else Space(d, gens=generators_from_spec(d, p, parse_partitions(extras)))
    ot = {o.name: o for o in orbit_types(d)}
    orbits = [ot[n] for n, k in hp["pattern"] for _ in range(k)]
    pts, wts = reconstruct_nodes_exact(hp, orbits)

    row = {"element": el, "n_nodes": len(pts), "space_dim": space.dim, "degree": space.P,
           "skip": None}
    # total weight (volume should be 1)
    total_w = sum(wts)
    row["total_weight"] = str(total_w)
    row["weight_error"] = str(total_w - 1)
    # expected node count from pattern
    expected = sum(o.size for o in orbits)
    row["node_count_ok"] = (len(pts) == expected)

    # exactness on U
    u_rows = [quad_error(a, pts, wts, d) for a in space.basis]
    u_err = max_abs(u_rows)
    row["U_max_abs_error"] = str(u_err)
    row["U_float_exp"] = _exp(u_err)

    # exactness on U·P_{p-2}
    q = p - 2
    gammas = set()
    base_mons = monomials(q, d + 1) if q >= 0 else [(0,) * (d + 1)]
    for a in space.basis:
        for g in base_mons:
            gammas.add(tuple(x + y for x, y in zip(a, g)))
    prod_rows = [quad_error(g, pts, wts, d) for g in gammas]
    prod_err = max_abs(prod_rows)
    row["Up_max_abs_error"] = str(prod_err)
    row["Up_float_exp"] = _exp(prod_err)
    row["n_products"] = len(gammas)

    row["pass"] = (row["node_count_ok"]
                   and abs(float(total_w - 1)) < 1e-20
                   and float(u_err) < 1e-20
                   and float(prod_err) < 1e-20)
    return row


def _read_header(src):
    rel = src
    while rel.startswith("../") or rel.startswith("./"):
        rel = rel[3:]
    path = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", rel))
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if isinstance(r, dict) and "header" in r and isinstance(r["header"], dict):
            h = r["header"]
            return h["d"], h["p"], h.get("pm"), h.get("extras", "")
    raise ValueError(f"no header in {path}")


def _exp(fr):
    f = float(fr)
    if f == 0:
        return "-inf"
    import math
    return f"{f:.2e}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--select", help="comma-separated element names")
    a = ap.parse_args()

    hiprecs = sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "elements", "*-hiprec.json")))
    if a.select:
        want = {s.strip() for s in a.select.split(",") if s.strip()}
        hiprecs = [h for h in hiprecs if os.path.basename(h)[: -len("-hiprec.json")] in want]

    if not hiprecs:
        sys.exit("no elements found")

    header = f"{'element':16s} {'nodes':>6s} {'dimU':>5s} {'P':>3s} {'wt-err':>10s} {'U-err':>9s} {'U.Pq-err':>10s} pass"
    print(header, flush=True)
    all_ok = True
    n = 0
    for h in hiprecs:
        r = check_element(h)
        n += 1
        werr = _exp(Fraction(r["weight_error"]))
        all_ok = all_ok and r["pass"]
        mark = "" if r["pass"] else "  <-- FAIL"
        print(f"{r['element']:16s} {r['n_nodes']:6d} {r['space_dim']:5d} {r['degree']:3d} "
              f"{werr:>10s} {r['U_float_exp']:>9s} {r['Up_float_exp']:>10s} {str(r['pass'])}{mark}", flush=True)

    print("", flush=True)
    print(f"[{n} elements] " + ("ALL PASS: every stored point integrates U and U.P_{p-2} to input precision."
           if all_ok else "SOME ELEMENTS FAILED the exactness check."), flush=True)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()

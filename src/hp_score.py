"""Dispersion score with the 40-digit stiffness (exact, or a quadrature rule via 40-digit Lagrange gradients).

The float stiffness used inside p6_anneal.py builds the Lagrange basis from the float Vandermonde. At degree 5
its roundoff in e(kh) is ~2-4e-10, enough to change e(kh=1.25) by 2-3x depending on the BLAS thread count, so
anneal results at small kh must be re-scored here before they are trusted.

usage (from src/): hp_score.py OUT.jsonl SRC:ZFILE [SRC:ZFILE ...] [--rule RULE.json] [--ks 1.25,1.5,2,3]
  SRC: a maxmin.py result file (for the spec); ZFILE: a z list or {"z": ...}; or a bare element JSON path.
Score at each kh: unknowns_per_cell * sqrt(Bloch lambda_max) * e(kh)^(2/p).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import json
from multiprocessing import Pool
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def job(args):
    src, rule, ks = args
    from scipy.linalg import eigh
    from fem_test import load_element, reference_matrices_hp
    from p6_dispersion import bloch_ops, DIRS
    f, _, zf = src.partition(":")
    tmp = None
    if zf:
        from screen_score import element
        z = json.load(open(zf))
        z = z["z"] if isinstance(z, dict) else z
        name = os.path.basename(zf).replace(".json", "")
        e, ok, _ = element(json.load(open(f))["spec"], z, name)
        if not ok:
            return {"src": src, "valid": False, "why": e["valid"][1]}
        tmp = os.path.join(ROOT, "scratch", f"hp_{os.getpid()}_{name}.json")
        json.dump(e, open(tmp, "w"))
        path = tmp
    else:
        path = f
    try:
        e, space, X, W = load_element(path)
        if rule:
            from stiffness_verify import load_rule, lagrange_gradients_hp, quad_stiffness
            _, Xq, Wq = load_rule(rule)
            Sl = quad_stiffness(lagrange_gradients_hp(space, X, Xq), Wq)
        else:
            Sl, _ = reference_matrices_hp(space, X, W)
    finally:
        if tmp:
            os.remove(tmp)
    A, n = bloch_ops(X, W, Sl)
    lm = max(eigh(A(np.array(t) * np.pi), eigvals_only=True)[-1] for t in np.ndindex(2, 2, 2))
    errs = {k: max(abs(eigh(A(k * d), eigvals_only=True, subset_by_index=[0, 0])[0] - k * k) / (k * k)
                   for d in DIRS) for k in ks}
    p = e["degree"]
    return {"src": src, "valid": True, "rule": os.path.basename(rule) if rule else "exact", "unknowns_per_cell": n,
            "bloch_lambda_max": float(lm), "min_wn": float(W.min() * len(W)),
            "dispersion_error": {str(k): float(v) for k, v in errs.items()},
            "score": {str(k): float(n * np.sqrt(lm) * v ** (2 / p)) for k, v in errs.items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out"); ap.add_argument("srcs", nargs="+")
    ap.add_argument("--rule", default="")
    ap.add_argument("--ks", default="1.25,1.5,2,3")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    ks = tuple(float(k) for k in a.ks.split(","))
    with Pool(a.workers) as pool, open(a.out, "w") as fo:
        for r in pool.imap(job, [(s, a.rule, ks) for s in a.srcs]):
            fo.write(json.dumps(r) + "\n")
            if r["valid"]:
                print(f"{r['src']}: lmax {r['bloch_lambda_max']:.5g} " + " ".join(
                    f"e{k} {v:.3g}" for k, v in r["dispersion_error"].items()) + "  score " + " ".join(
                    f"{k}:{v:.4g}" for k, v in r["score"].items()), flush=True)
            else:
                print(f"{r['src']}: invalid ({r['why']})", flush=True)


if __name__ == "__main__":
    main()

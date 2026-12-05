"""Stage-1 scan of Mulder-type spaces U(p, p1, p2, p3): dimension, per-subsimplex node counts,
equation count and the best unknowns-minus-equations gap over the character-filtered patterns.

usage: pm_scan.py --p 5 --p1 5,6,7 --p2 6..9 --p3 7..10 --out ../results/p5_pm_scan.jsonl
"""
import argparse
import json
from multiprocessing import Pool

from mlcore import Space, invariant_equations
from mlsearch import trace_counts, enumerate_patterns


def rng_arg(s):
    if ".." in s:
        a, b = s.split("..")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def scan(pm):
    p = pm[0]
    try:
        space = Space(3, pm=pm)
    except Exception as ex:  # noqa: BLE001
        return {"pm": pm, "error": repr(ex)}
    counts = trace_counts(space)
    rec = {"pm": pm, "dim": space.dim, "counts": counts}
    if any(v < 0 for v in counts.values()):
        rec["error"] = "negative counts"
        return rec
    D, rows = invariant_equations(space, p - 2, "new")
    neq = len(rows)
    pats, rejected, _, ot = enumerate_patterns(space, counts)
    scored = []
    for pat in pats:
        orbits = [ot[n] for n, c in pat for _ in range(c)]
        nunk = sum(o.nparams for o in orbits) + len(orbits)
        scored.append((nunk - neq, pat))
    scored.sort(key=lambda t: -t[0])
    rec.update(equations=neq, patterns=len(pats), rejected=rejected,
               best_gap=scored[0][0] if scored else None,
               top=[{"gap": g, "pattern": pat} for g, pat in scored[:5]])
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, required=True)
    ap.add_argument("--p1", type=rng_arg, required=True)
    ap.add_argument("--p2", type=rng_arg, required=True)
    ap.add_argument("--p3", type=rng_arg, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pms = [(a.p, p1, p2, p3) for p1 in a.p1 for p2 in a.p2 for p3 in a.p3 if a.p <= p1 <= p2 <= p3]
    with Pool(a.workers) as pool, open(a.out, "w") as f:
        for rec in pool.imap(scan, pms):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(rec["pm"], rec.get("dim"), rec.get("equations"), rec.get("best_gap"), rec.get("error", ""),
                  flush=True)


if __name__ == "__main__":
    main()

"""Sweep enrichment spaces U = P_p + (face orbits) + (interior orbits) and search each.

Stage 1 (serial, exact): enumerate subsets of candidate monomial orbits, build the
space, drop duplicates (same span), compute node counts per sub-simplex,
equation count and character-compatible node patterns.
Stage 2 (parallel): Levenberg-Marquardt random-start search on every
(space, pattern) with #unknowns >= #equations, smallest node count first.

Output: JSON lines (one per task) in --out; a summary line per space in --spaces-out.
"""

import argparse
import json
import sys
import time
import hashlib
from itertools import combinations
from multiprocessing import Pool
import numpy as np

from mlcore import (Space, monomials, partition_of, homogenize, generators_from_spec,
                    invariant_equations, EquationSystem, PRIMES)
from mlsearch import trace_counts, enumerate_patterns, search_pattern, dedupe


def candidate_partitions(d, degs, support):
    out = []
    for D in degs:
        seen = set()
        for e in monomials(D, d + 1):
            lam = partition_of(e)
            if sum(1 for x in lam if x > 0) == support and lam not in seen:
                seen.add(lam)
                out.append(tuple(x for x in lam if x > 0))
    return out


def span_key(space):
    """Canonical hash of the span (reduced row echelon form mod a prime)."""
    p = PRIMES[0]
    mons = monomials(space.P, space.d + 1)
    col = {m: i for i, m in enumerate(mons)}
    rows = []
    for a in space.basis:
        rows.append({col[e]: c % p for e, c in homogenize(a, space.P).items()})
    piv = {}
    for r in rows:
        r = {c: v for c, v in r.items() if v}
        for c in sorted(piv):
            if c in r:
                f = r[c]
                for cc, vv in piv[c].items():
                    nv = (r.get(cc, 0) - f * vv) % p
                    if nv:
                        r[cc] = nv
                    else:
                        r.pop(cc, None)
        if r:
            c = min(r)
            inv = pow(r[c], p - 2, p)
            r = {cc: vv * inv % p for cc, vv in r.items()}
            for k in list(piv):
                if c in piv[k]:
                    f = piv[k][c]
                    nr = dict(piv[k])
                    for cc, vv in r.items():
                        nv = (nr.get(cc, 0) - f * vv) % p
                        if nv:
                            nr[cc] = nv
                        else:
                            nr.pop(cc, None)
                    piv[k] = nr
            piv[c] = r
    h = hashlib.sha1()
    for c in sorted(piv):
        h.update(repr(sorted(piv[c].items())).encode())
    return h.hexdigest()


def fmt(parts):
    return ",".join(".".join(map(str, l)) for l in parts)


_W = {}


def worker_init(d, p, criterion):
    _W["d"], _W["p"], _W["criterion"] = d, p, criterion


def stage1_eval(job):
    """Exact stage-1 analysis of one candidate space (runs in a worker)."""
    extras_s, max_nodes, max_extra = job[:3]
    min_nodes = job[3] if len(job) > 3 else 0
    d, p = _W["d"], _W["p"]
    extras = [tuple(int(c) for c in s.split(".")) for s in extras_s.split(",") if s]
    space = Space(d, gens=generators_from_spec(d, p, extras))
    if space.dim > max_nodes or space.dim < min_nodes:
        return None
    counts = trace_counts(space)
    if any(v < 0 for v in counts.values()):
        return None
    key = span_key(space)
    D, rows = invariant_equations(space, p - 2, _W["criterion"])
    pats, rejected, chi, ot_by_name = enumerate_patterns(space, counts)
    neq = len(rows)
    rec = {"extras": extras_s, "dim": space.dim, "counts": counts, "equations": neq,
           "patterns": len(pats), "rejected": rejected, "feasible": 0}
    feas = []
    rec["best_gap"] = None
    for pat in pats:
        orbits = [ot_by_name[n] for n, c in pat for _ in range(c)]
        nunk = sum(o.nparams for o in orbits) + len(orbits)
        if rec["best_gap"] is None or nunk - neq > rec["best_gap"]:
            rec["best_gap"] = nunk - neq
        if nunk < neq or nunk - neq > max_extra:
            continue
        feas.append((pat, nunk))
    rec["feasible"] = len(feas)
    return key, rec, feas


def run_task(task):
    d, p = _W["d"], _W["p"]
    extras = [tuple(int(c) for c in s.split(".")) for s in task["extras"].split(",") if s]
    space = Space(d, gens=generators_from_spec(d, p, extras))
    D, rows = invariant_equations(space, p - 2, _W["criterion"])
    eqs = EquationSystem(d, D, rows)
    from mlcore import orbit_types
    ot_by_name = {o.name: o for o in orbit_types(d)}
    rng = np.random.default_rng(task["seed"])
    t0 = time.time()
    prob, sols, best = search_pattern(space, eqs, task["pattern"], ot_by_name, task["starts"], rng,
                                      task["iters"], penalty_delta=task.get("penalty", 1e-4))
    sols = dedupe(sols)
    task = dict(task)
    task.update({"best_residual2": float(best), "n_solutions": len(sols),
                 "rejected": getattr(search_pattern, "last_reasons", {}),
                 "seconds": round(time.time() - t0, 1), "solutions": sols})
    return task


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--d", type=int, default=3)
    ap.add_argument("--p", type=int, required=True)
    ap.add_argument("--face-degs", type=str, default="")
    ap.add_argument("--int-degs", type=str, default="")
    ap.add_argument("--max-face", type=int, default=2)
    ap.add_argument("--max-int", type=int, default=2)
    ap.add_argument("--max-nodes", type=int, default=10**9)
    ap.add_argument("--min-nodes", type=int, default=0)
    ap.add_argument("--criterion", choices=["new", "old"], default="new")
    ap.add_argument("--starts", type=int, default=100)
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--max-extra-unknowns", type=int, default=6,
                    help="skip patterns with more than this many unknowns beyond the equation count")
    ap.add_argument("--stage1-only", action="store_true")
    ap.add_argument("--from-spaces", type=str,
                    help="skip stage-1 enumeration: re-analyse the spaces with best_gap >= 0 in this *_spaces.jsonl")
    ap.add_argument("--out", type=str, required=True)
    a = ap.parse_args()

    d, p = a.d, a.p
    fdegs = [int(x) for x in a.face_degs.split(",") if x]
    idegs = [int(x) for x in a.int_degs.split(",") if x]
    if d == 3:
        fc = candidate_partitions(d, fdegs, 3)
        ic = candidate_partitions(d, idegs, 4)
    else:
        fc = []
        ic = candidate_partitions(d, idegs, 3)
    face_sets = [c for k in range(a.max_face + 1) for c in combinations(fc, k)]
    int_sets = [c for k in range(a.max_int + 1) for c in combinations(ic, k)]
    print(f"candidates: face {len(fc)} interior {len(ic)}; subsets {len(face_sets)} x {len(int_sets)}",
          flush=True)

    t0 = time.time()
    seen = set()
    tasks = []
    nspaces = 0
    spaces_out = open(a.out.replace(".jsonl", "") + "_spaces.jsonl", "w", encoding="utf-8")
    seed = a.seed
    if a.from_spaces:
        prev = [json.loads(l) for l in open(a.from_spaces, encoding="utf-8")]
        jobs = [(r["extras"], a.max_nodes, a.max_extra_unknowns, a.min_nodes) for r in prev
                if r.get("best_gap") is not None and r["best_gap"] >= 0]
    else:
        jobs = [(fmt(list(F) + list(I)), a.max_nodes, a.max_extra_unknowns, a.min_nodes)
                for F in face_sets for I in int_sets]
    with Pool(a.workers, initializer=worker_init, initargs=(d, p, a.criterion)) as pool:
        results = pool.map(stage1_eval, jobs, chunksize=8)
    for res in results:
        if res is None:
            continue
        key, rec, feas = res
        if key in seen:
            continue
        seen.add(key)
        nspaces += 1
        for pat, nunk in feas:
            seed += 1
            tasks.append({"extras": rec["extras"], "dim": rec["dim"], "pattern": pat,
                          "unknowns": nunk, "equations": rec["equations"], "seed": seed,
                          "starts": a.starts, "iters": a.iters})
        spaces_out.write(json.dumps(rec) + "\n")
    spaces_out.close()
    tasks.sort(key=lambda t: (t["dim"], t["unknowns"] - t["equations"]))
    print(f"stage 1: {nspaces} distinct spaces, {len(tasks)} tasks, {time.time() - t0:.0f}s", flush=True)
    if a.stage1_only:
        for t in tasks[:50]:
            print(json.dumps({k: t[k] for k in ("extras", "dim", "pattern", "unknowns", "equations")}))
        return

    with open(a.out, "a") as out, Pool(a.workers, initializer=worker_init,
                                       initargs=(d, p, a.criterion)) as pool:
        out.write(json.dumps({"header": vars(a), "command": " ".join(sys.argv), "tasks": len(tasks)}) + "\n")
        done = 0
        for res in pool.imap_unordered(run_task, tasks):
            done += 1
            out.write(json.dumps(res) + "\n")
            out.flush()
            if res["n_solutions"]:
                print(f"[{done}/{len(tasks)}] FOUND n={res['dim']} extras={res['extras']} "
                      f"pattern={res['pattern']} sols={res['n_solutions']} "
                      f"minw={max(s['min_weight'] for s in res['solutions']):.3g}", flush=True)
            elif done % 50 == 0:
                print(f"[{done}/{len(tasks)}] {time.time() - t0:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()

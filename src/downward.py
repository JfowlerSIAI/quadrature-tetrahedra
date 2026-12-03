"""Downward neighbours of Mulder-type spaces: remove 1..k monomial orbits from U(pm)
(written as P_p + orbits) and keep subspaces whose best unknowns-equations gap is >= 0.
Runs the exact stage-1 analysis of spacesweep in parallel. Writes a *_spaces.jsonl
compatible with spacesweep --from-spaces.
"""
import argparse, json, sys, time
from itertools import combinations
from multiprocessing import Pool
from mlcore import monomials, partition_of
from spacesweep import worker_init, stage1_eval, fmt


def orbits_of(pm, d=3):
    p = pm[0]
    out = set()
    for m, pk in enumerate(pm):
        for D in range(p + 1, pk + 1):
            for e in monomials(D, d + 1):
                if sum(1 for x in e if x > 0) >= m + 1:
                    lam = tuple(x for x in partition_of(e) if x > 0)
                    out.add(lam)
    return sorted(out, key=lambda l: (sum(l), l))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pm", action="append", required=True)
    ap.add_argument("--remove", type=int, default=2)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    jobs = set()
    for s in a.pm:
        pm = tuple(int(x) for x in s.split(","))
        orbs = orbits_of(pm)
        for k in range(0, a.remove + 1):
            for rem in combinations(orbs, k):
                keep = [o for o in orbs if o not in rem]
                jobs.add(fmt(keep))
        p = pm[0]
    print(f"{len(jobs)} candidate spaces", flush=True)
    t0 = time.time()
    with Pool(a.workers, initializer=worker_init, initargs=(3, p, "new")) as pool:
        res = pool.map(stage1_eval, [(j, 10**9, 10) for j in sorted(jobs)], chunksize=4)
    seen, out = set(), open(a.out, "w", encoding="utf-8")
    n = 0
    for r in res:
        if r is None:
            continue
        key, rec, feas = r
        if key in seen:
            continue
        seen.add(key)
        n += 1
        out.write(json.dumps(rec) + "\n")
    out.close()
    print(f"{n} distinct spaces in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

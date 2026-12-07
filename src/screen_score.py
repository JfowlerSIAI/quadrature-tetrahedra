"""Dispersion-score every valid solution in maxmin / anneal-margin / Bloch-anneal result files.

Each valid z is written as a temporary element JSON (results/scratch/screen_*.json) and scored with
p6_dispersion.score: unknowns_per_cell * sqrt(Bloch lambda_max) * e(kh)^(2/p), at kh=3 ("score", as in
F15-F17) and at kh=1 ("score_k1", asymptotic regime). Used to pick which
positive solution of a space to Bloch-anneal, rather than annealing the first one found.

usage (from src/): screen_score.py OUT.jsonl SRC [SRC ...]
  SRC: maxmin.py result file (valid results), or FILE.json:ZFILE (a z list, a {"z": ...} dict,
       or an anneal-margin list whose entries are kept when margin > 0) scored against the maxmin FILE.
"""
import argparse
import json
import os
from multiprocessing import Pool

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def element(spec, z, name):
    import numpy as np
    from maxmin import setup, _G
    setup(spec)
    prob = _G["prob"]
    from maxmin import canonicalize
    z = canonicalize(prob, z)
    ts, w = prob.split(z)
    ok, why = prob.valid(z)
    X, W = prob.nodes(z)
    pm = [int(x) for x in spec["pm"].split(",")]
    return {"name": name, "degree": spec["p"], "dim": 3, "nodes": int(len(W)),
            "space": "U(" + ",".join(map(str, pm)) + ")", "pattern": spec["pattern"],
            "orbit_representatives_barycentric": [list(map(float, o.rep(t))) for o, t in zip(prob.orbits, ts)],
            "weights_per_node": list(map(float, w)), "params": [list(map(float, t)) for t in ts],
            "valid": [bool(ok), why]}, ok, float(np.min(w) * len(W))


def job(args):
    spec, z, name, src = args
    from p6_dispersion import score
    e, ok, wmin = element(spec, z, name)
    if not ok:
        return {"name": name, "src": src, "valid": False, "why": e["valid"][1]}
    path = os.path.join(ROOT, "scratch", f"screen_{os.getpid()}_{name}.json")
    json.dump(e, open(path, "w"))
    try:
        s = score(path, ks=(1.0, 2.0, 3.0))
    finally:
        os.remove(path)
    # asymptotic score: the kh=1 error is in the (kh)^(2p) regime, kh=3 is not always
    s["score_k1"] = s["unknowns_per_cell"] * s["bloch_lambda_max"] ** 0.5 * s["dispersion_error"]["1.0"] ** (2 / spec["p"])
    s.update({"name": name, "src": src, "valid": True, "min_wn": wmin, "z": list(map(float, z))})
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out"); ap.add_argument("srcs", nargs="+")
    ap.add_argument("--workers", type=int, default=20)
    a = ap.parse_args()
    jobs = []
    for s in a.srcs:
        f, _, zf = s.partition(":")
        d = json.load(open(f))
        tag = os.path.basename(f).replace(".json", "")
        if not zf:
            for r in d["results"]:
                if r.get("valid"):
                    jobs.append((d["spec"], r["z"], f"{tag}_{r['index']}", s))
            continue
        zd = json.load(open(zf))
        if isinstance(zd, dict):
            jobs.append((d["spec"], zd["z"], f"{tag}_{os.path.basename(zf).replace('.json', '')}", s))
        elif zd and isinstance(zd[0], dict):
            for r in zd:
                if r["margin"] > 0:
                    jobs.append((d["spec"], r["z"], f"{tag}_{r['index']}_s{r['seed']}", s))
        else:
            jobs.append((d["spec"], zd, f"{tag}_{os.path.basename(zf).replace('.json', '')}", s))
    print(len(jobs), "candidates", flush=True)
    res = []
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(job, jobs):
            res.append(r)
            if r["valid"]:
                print(f"{r['name']}: lmax {r['bloch_lambda_max']:.4g} e3 {r['dispersion_error']['3.0']:.3g} "
                      f"score {r['score']:.4g} k1 {r['score_k1']:.3g} n_cell {r['unknowns_per_cell']}", flush=True)
    res.sort(key=lambda r: r.get("score", float("inf")))
    with open(a.out, "w") as fo:
        for r in res:
            fo.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()

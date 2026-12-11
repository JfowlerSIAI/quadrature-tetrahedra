"""Score the accepted rules of a stiffness_neighbors.py run on an element (stiffness_family.Scorer).

  python src/stiffness_nbscore.py results/stiffness/fam/nb2_ML6n283.json results/elements/ML6n311b.json \
      --per-config 12 --out results/stiffness/fam/nb2_ML6n283_scores_ML6n311b.jsonl
Writes one JSON line per rule; --save-best K writes the K best as rule JSONs next to --out.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import json
import sys
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stiffness_search import rule_points, INTERIOR
from stiffness_family import Scorer, ROOT
from mlcore import orbit_types

_W = {}


def _init(element, kref, cache, rate=None):
    if rate:  # F23 rate objective (bloch_hp.py)
        from bloch_hp import RateScorer
        _W["sc"] = RateScorer(element, rate[0], rate[1], cache)
    else:
        _W["sc"] = Scorer(element, kref, kref, cache)


def _job(args):
    i, r = args
    X, W = rule_points(tuple(r["K"]), r["params"], r["weights"])
    from stiffness_search import spurious_free
    out = _W["sc"].score(X, W)
    out.update({"index": i, "K": r["K"], "npts": r["npts"], "min_weight_x_n": r["min_weight_x_n"],
                "min_bary": float(X.min()), "c7_element": bool(spurious_free(_W["sc"].space, X)[0])})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("nb"); ap.add_argument("element_json")
    ap.add_argument("--kref", default="2,3")
    ap.add_argument("--per-config", type=int, default=12, help="score at most this many rules per configuration")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--save-best", type=int, default=0)
    ap.add_argument("--rate-ks", default="", help="rate objective (bloch_hp.py): kh list")
    ap.add_argument("--rate-band", default="", help="rate objective: the ks whose worst constant is scored")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    kref = tuple(float(x) for x in a.kref.split(","))
    d = json.load(open(a.nb))
    rules = [r for r in d["rules"] if r["c7"]]
    by = {}
    for i, r in enumerate(rules):
        by.setdefault(tuple(r["K"]), []).append((i, r))
    rng = np.random.default_rng(0)
    tasks = []
    for K, lst in by.items():
        pick = rng.permutation(len(lst))[:a.per_config]
        tasks += [lst[j] for j in sorted(pick)]
    import hashlib  # keyed on the element's contents, as in stiffness_family.py
    h = hashlib.sha1(open(a.element_json, "rb").read()).hexdigest()[:10]
    cache = os.path.join(ROOT, "scratch", "lagC_" + os.path.basename(a.element_json).replace(".json", f"_{h}.pkl"))
    if not os.path.exists(cache):
        Scorer(a.element_json, kref, kref, cache)
    res = []
    rate = None
    if a.rate_ks:
        rk = tuple(float(x) for x in a.rate_ks.split(","))
        rate = (rk, tuple(float(x) for x in a.rate_band.split(",")) if a.rate_band else rk)
    with Pool(a.workers, initializer=_init, initargs=(a.element_json, kref, cache, rate)) as pool, open(a.out, "w") as fo:
        for r in pool.imap_unordered(_job, tasks):
            fo.write(json.dumps(r) + "\n"); fo.flush()
            res.append(r)
            es = " ".join(f"e{k} {v:.3g}" for k, v in list(r["dispersion_error"].items())[-2:])
            print(f"{r['npts']} K={tuple(r['K'])} #{r['index']}: lmax {r['bloch_lambda_max']:.5g} "
                  f"{es} score {r['score']:.4g} "
                  f"min w*n {r['min_weight_x_n']:.3f} min bary {r['min_bary']:.4f} c7 {r['c7_element']}", flush=True)
    ok = sorted([r for r in res if r["c7_element"]], key=lambda r: r["score"])
    ot = {o.name: o for o in orbit_types(3)}
    for k, r in enumerate(ok[:a.save_best]):
        src = rules[r["index"]]
        X, W = rule_points(tuple(src["K"]), src["params"], src["weights"])
        types = [n for c, n in zip(src["K"], INTERIOR) for _ in range(c)]
        name = f"{d['element']}-nb-q{src['npts']}-{k}"
        rj = {"name": name, "element": d["element"], "points": int(len(W)), "K": src["K"],
              "source": f"stiffness_neighbors.py ({os.path.basename(a.nb)}), rule {r['index']}; score {r['score']:.1f} "
                        f"on {os.path.basename(a.element_json)}",
              "orbits": [{"type": t, "params": p, "representative": list(map(float, ot[t].rep(np.array(p)))),
                          "weight_volume1": w} for t, p, w in zip(types, src["params"], src["weights"])],
              "points_barycentric": X.tolist(), "weights_volume1": W.tolist()}
        json.dump(rj, open(os.path.join(os.path.dirname(a.out), name + ".json"), "w"), indent=1)


if __name__ == "__main__":
    main()

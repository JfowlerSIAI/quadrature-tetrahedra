"""Recompute the objective of stored spaceopt.py outputs from their own space rows (GitHub issue 17).

Before the fix of issue 17, evolve could log and checkpoint its best score beside slightly different parameters.
Final outputs were re-evaluated by the driver, checkpoints (.ckpt, _g*.json, _last.json) were not. This compares
the recorded score of each file with the score of the space rows stored in it. The element, objective, kref and
rule are read off the file name, because checkpoints do not store them.

usage (from src/): spaceopt_rescore.py ../results/spaceopt_*.json [...ckpt]
"""
import json
import os
import re
import sys

import numpy as np

from fem_test import load_element
from spaceopt import Setup, stiffness_monomials

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
RULES = {"ch209f": "stiffness/rate/fam5S_ch209_ch209.json", "ch209": "stiffness/atlas/CA-T3-15-209-PI-CH.json",
         "ch248": "stiffness/atlas/CA-T3-16-248-PI-CH.json", "a91": "stiffness/atlas/CA-T3-11-91-PI-MPC.json",
         "js110": "stiffness/atlas/CA-T3-11-110-PI-JS.json", "q209": "stiffness/ML5n129qS-stiffness-q209.json"}
ELEMENTS = {"n88d": "ML4n88d", "n129q": "ML5n129q", "n156": "ML5n156a", "n272": "ML6n272", "n298": "ML6n298"}
OBJECTIVES = {"bloch": "bloch", "score": "score", "rule": "score", "rate": "rate"}


def rescore(path):
    d = json.load(open(path))
    if not d.get("space_rows_homog_D"):
        return None
    words = re.split(r"[_.]", os.path.basename(path))
    s = Setup.__new__(Setup)  # evaluate() needs only these fields, not the search setup
    s.objective = OBJECTIVES[words[1]]
    el = os.path.join(RES, "elements", ELEMENTS[words[2]] + ".json")
    s.e, space, s.X, s.W = load_element(el)
    s.p, s.n = s.e["degree"], space.dim
    s.kref = {"n88d": (1.5, 2.5), "n298": (2.0, 3.0)}.get(words[2], (2.0, 2.5))
    if s.objective == "rate":
        from bloch_hp import BlochHP
        s.kref = (0.5, 0.75, 1.0, 1.25, 2.0) + ((3.0,) if "kh3" in words else ())
        s.hp = BlochHP(el)
    s.mons = [tuple(m) for m in d["monomials"]]
    s.MX = np.prod(s.X[:, None, :] ** np.array(s.mons, dtype=float)[None], axis=2)
    s.face_idx = [i for i, m in enumerate(s.mons) if m[3] == 0]
    U = np.array(d["space_rows_homog_D"])
    sv = np.linalg.svd(U[:, s.face_idx], compute_uv=False)
    s.face_trace_dim = int((sv > 1e-9 * sv[0]).sum())
    s.rule = next((os.path.join(RES, r) for k, r in RULES.items() if k in words), None)
    s.S = s.Gq = None
    if s.rule:
        from stiffness_search import gradient_matrix
        from stiffness_verify import load_rule

        class B:
            basis = s.mons
        _, Xq, Wq = load_rule(s.rule)
        s.Gq, s.Wq, s.nq = gradient_matrix(B, Xq), np.asarray(Wq, float), len(Wq)
        s.Xq_rule, s.Wq_rule = Xq, Wq
    else:
        D = sum(s.mons[0])
        s.S = stiffness_monomials(s.mons, os.path.join(RES, "scratch", f"stiff_mon_D{D}.npy"))
    s.space_rows = lambda c: U
    actual, why = s.evaluate(None)
    return d.get("checkpoint", "final"), d.get("lambda_max_h2_N1", d.get("lambda_max_h2")), actual, why


if __name__ == "__main__":
    for path in sys.argv[1:]:
        r = rescore(path)
        name = os.path.basename(path)
        if r is None:
            print(f"{name}: no space rows stored")
            continue
        gen, rec, actual, why = r
        print(f"{name:50s} gen {gen!s:>5}  recorded {rec:.6g}  actual {actual:.6g}  ratio {actual / rec:.5f} {why}", flush=True)

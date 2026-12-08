"""Write an element JSON (fem_test.load_element format) and a certify-ready .jsonl from a maxmin
result file and a solution vector z.

usage: z_to_element.py maxmin.json ZSOURCE NAME [--note TEXT]
  ZSOURCE: an integer (index into maxmin results), or a JSON file holding a list or {"z": [...]}
Writes ../results/elements/NAME.json and ../results/p{p}_NAME.jsonl.
"""
import argparse
import json
import os
import numpy as np
from maxmin import setup, _G, canonicalize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("zsource"); ap.add_argument("name")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    data = json.load(open(a.src))
    spec = data["spec"]
    setup(spec)
    prob = _G["prob"]
    if a.zsource.isdigit():
        z = data["results"][int(a.zsource)]["z"]
    else:
        z = json.load(open(a.zsource))
        z = z["z"] if isinstance(z, dict) else z
    z = canonicalize(prob, np.array(z))  # same node set, canonical orbit parameters (F20)
    ts, w = prob.split(z)
    ok, why = prob.valid(z)
    X, W = prob.nodes(z)
    pm = [int(x) for x in spec["pm"].split(",")]
    params = [list(map(float, t)) for t in ts]
    reps = [list(map(float, o.rep(t))) for o, t in zip(prob.orbits, ts)]
    e = {"name": a.name, "degree": spec["p"], "dim": 3, "nodes": int(len(W)),
         "space": "U(" + ",".join(map(str, pm)) + ")", "pattern": spec["pattern"],
         "criterion": f"exact on U x P_{spec['p'] - 2} (Geevers et al. 2018)",
         "orbit_representatives_barycentric": reps, "weights_per_node": list(map(float, w)),
         "params": params, "found_by": a.note or f"{a.src} {a.zsource}", "valid": [bool(ok), why]}
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
    json.dump(e, open(os.path.join(root, "elements", a.name + ".json"), "w"), indent=1)
    with open(os.path.join(root, f"p{spec['p']}_{a.name}.jsonl"), "w") as f:
        f.write(json.dumps({"header": {"d": 3, "p": spec["p"], "extras": "", "pm": pm, "pattern": spec["pattern"]},
                            "command": a.note or f"{a.src} {a.zsource}"}) + "\n")
        f.write(json.dumps({"seed": 0, "params": params, "weights": list(map(float, w))}) + "\n")
    print(a.name, len(W), "nodes; valid:", ok, why, "; min w*n:", float(np.min(w) * len(W)))


if __name__ == "__main__":
    main()

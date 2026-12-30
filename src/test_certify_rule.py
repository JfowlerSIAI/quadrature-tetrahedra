"""Run from the repository root with python src/test_certify_rule.py."""
import io
import json
import re
import sys
from contextlib import redirect_stdout
from itertools import combinations
from unittest.mock import patch

from flint import arb, ctx

import certify_rule as cr


def test_a91():
    path = "results/stiffness/atlas/CA-T3-11-91-PI-MPC.json"
    for bits in (256, 320):
        with ctx.workprec(bits):
            ok, points, weights = cr.certified_points(path, 11)
            assert ok and len(points) == 91
            distances = []
            for p, q in combinations(points, 2):
                d = [a - b for a, b in zip(p, q)]
                dd = sum(x * x for x in d)
                assert dd.is_finite() and dd > 0
                distances.append(dd.lower())
            assert len(distances) == 4095 and sum(v < arb("0.012") for v in distances) == 12
            gap = min(abs(a - b).lower() for p in points[-72:] for a, b in combinations(p, 2))
            bounds = [min(w.lower() for w in weights), min(c.lower() for p in points for c in p),
                      min(distances), gap]
            args = ["certify_rule", path, "--degree", "11", "--prec", str(bits), "--out", "memory"]
            out, log = io.StringIO(), io.StringIO()
            with patch.object(cr, "krawczyk", wraps=cr.krawczyk) as run, patch.object(sys, "argv", args):
                with patch.object(cr, "open", return_value=out), redirect_stdout(log):
                    cr.main()
            data = json.loads(out.getvalue())
            assert data["proven"]
            assert 0.0072 < data["min_sqdist_lb"] < 0.0073
            system, y, radius = run.call_args.args
            _, box, _width, _ = cr.krawczyk(system, y, radius)
            width = max(abs(v - yi).upper() for v, yi in zip(box, y))
            assert arb(data["contraction"]) >= width
            assert arb(str(data["contraction"])) >= width
            assert arb(log.getvalue().split("|K - y| <= ")[1].split(",")[0]) >= width
            assert all(cr.squared_distance(p, q).is_finite() for p, q in combinations(points, 2))
            keys = ["min_weight_lb", "min_bary_lb", "min_sqdist_lb", "r12_gap_lb"]
            printed = re.findall(r">= (\S+)", log.getvalue())
            assert len(printed) == 4
            for key, token, bound in zip(keys, printed, bounds):
                value = data[key]
                assert 0 < arb(value) <= bound and arb(str(value)) <= bound, key
                assert 0 < arb(token.rstrip(",")) <= bound, key


if __name__ == "__main__":
    test_a91()

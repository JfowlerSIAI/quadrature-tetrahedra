"""Tests for quadrature_exactness.py. usage (from src/): quadrature_exactness_test.py

Independent re-verification guard for standing assignment #1: a recorded element must be
a quadrature rule that integrates its space U and the product space U.P_{p-2} exactly.
These checks reuse none of certify.py / certify_uni.py -- they rebuild the node/weight set
from the stored high-precision parameters and compare quadrature sums to exact simplex
integrals in rational arithmetic. Guards:
 1. ML4n72 and ML4n88 (fast degree-4 elements) pass exactly (residual at input precision).
 2. The check is sensitive: perturbing one weight of ML4n72 by 1e-9 is detected as a failure
    (exactness error well above input precision), so a trivially-passing check is caught.
 3. Total weight equals 1 to input precision (volume normalisation)."""
import json
import os
import sys
import tempfile
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quadrature_exactness as qe

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "elements")
hp = lambda name: os.path.join(ROOT, name + "-hiprec.json")

r72 = qe.check_element(hp("ML4n72"))
r88 = qe.check_element(hp("ML4n88"))

print("ML4n72:", "U-err", r72["U_float_exp"], "U.Pq-err", r72["Up_float_exp"], "pass", r72["pass"])
print("ML4n88:", "U-err", r88["U_float_exp"], "U.Pq-err", r88["Up_float_exp"], "pass", r88["pass"])

assert r72["pass"], r72
assert r88["pass"], r88
# residual at input (50-digit) precision, not just "small"
assert float(r72["Up_float_exp"]) < 1e-40, r72["Up_float_exp"]
assert float(r88["Up_float_exp"]) < 1e-40, r88["Up_float_exp"]
# volume normalisation
assert abs(float(Fraction(r72["weight_error"]))) < 1e-40
assert abs(float(Fraction(r88["weight_error"]))) < 1e-40

# sensitivity: perturb one weight of ML4n72 by 1e-9 and confirm the check fails
d = json.load(open(hp("ML4n72")))
d["weights_per_node"][0] = str(float(d["weights_per_node"][0]) + 1e-9)
fd, tmp = tempfile.mkstemp(suffix=".bad.json")
os.close(fd)
json.dump(d, open(tmp, "w"))
rbad = qe.check_element(tmp)
os.remove(tmp)
print("ML4n72 perturbed weight:", "U-err", rbad["U_float_exp"], "pass", rbad["pass"])
assert not rbad["pass"], "perturbed weight must be detected as non-exact"
assert float(rbad["U_float_exp"]) > 1e-12, rbad["U_float_exp"]

print("all as expected")
"""Orbit parametrizations in mlsearch (issue #15). Run python src/canonical_test.py (a few seconds)."""
import json
import os
import unittest

import numpy as np

from mlcore import EquationSystem, Space, generators_from_spec, invariant_equations, orbit_types
from mlsearch import Problem, canonicalize, parse_partitions

ELEMENT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "elements", "ML5n115-hiprec.json")


class CanonicalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        hp = json.load(open(ELEMENT, encoding="utf-8"))
        space = Space(3, gens=generators_from_spec(3, 5, parse_partitions("4.1.1,3.2.1,3.3.1,4.1.1.1,4.2.1.1,3.2.2.1")))
        ot = {o.name: o for o in orbit_types(3)}
        cls.prob = Problem(EquationSystem(3, *invariant_equations(space, 3, "new")),
                           [ot[n] for n, k in hp["pattern"] for _ in range(k)])
        cls.z = np.array([float(v) for t in hp["params"] for v in t] + [float(w) for w in hp["weights_per_node"]])
        col = np.cumsum([0] + [o.nparams for o in cls.prob.orbits])
        cls.edges = [int(c) for c, o in zip(col, cls.prob.orbits) if o.name == "E"]

    def nodes(self, z):
        X, W = self.prob.nodes(z)
        A = np.round(np.column_stack([X, W]), 12)
        return A[np.lexsort(A.T)]

    def test_mirrored_edge_is_accepted(self):
        self.assertTrue(self.edges)
        self.assertEqual(self.prob.valid(self.z), (True, ""))
        for c in self.edges:
            z = self.z.copy()
            z[c] = 1 - z[c]
            self.assertEqual(self.prob.valid(z), (True, ""))
            zc = canonicalize(self.prob, z)
            np.testing.assert_allclose(zc, self.z, atol=1e-14)
            np.testing.assert_allclose(self.nodes(zc), self.nodes(z), atol=1e-11)

    def test_bad_elements_stay_rejected(self):
        c = self.edges[0]
        for t in (-0.1, 0.0, 0.5, 1.0, 1.2):  # outside, at a vertex, at the midpoint (6 nodes, not 12)
            z = self.z.copy()
            z[c] = t
            self.assertEqual(self.prob.valid(z), (False, "position"), t)
        z = self.z.copy()
        z[c], z[-1] = 1 - z[c], -z[-1]
        self.assertEqual(self.prob.valid(z), (False, "weight"))

    def test_i12_quarter_coordinate(self):
        # A full orbit with a = 1/4, in a positive rule for U(2,2,3,7) (#19).
        types = {o.name: o for o in orbit_types(3)}
        orbits = [types[n] for n in ("V", "E2", "F3", "I4", "I4", "I12")]
        space = Space(3, (2, 2, 3, 7))
        prob = Problem(EquationSystem(3, *invariant_equations(space, 0, "new")), orbits)
        mass = np.array([94461, 342960, 185085, 547840, 917504, 38400])
        w = mass / (2126250 * np.array([o.size for o in orbits]))
        for b in (1/8, 3/8):  # exchange the two singleton coordinates
            with self.subTest(b=b):
                z = np.r_[1/8, 5/16, 1/4, b, w]
                self.assertEqual(len(types["I12"].points([1/4, b])), 12)
                self.assertLess(np.linalg.norm(prob.residual_jac(z)[0]), 1e-12)
                self.assertEqual(prob.valid(z), (True, ""))

    def test_i12_rejects_collisions(self):
        orbit = next(o for o in orbit_types(3) if o.name == "I12")
        # (a, a, b, c) with b = a, c = a, b = c, or all four equal.
        for t in ((1/8, 1/8), (1/8, 5/8), (1/8, 3/8), (1/4, 1/4)):
            self.assertLess(len(orbit.points(t)), 12)
            self.assertFalse(orbit.check(t), t)

    def test_every_generic_orbit_has_a_canonical_form(self):
        """Any interior-of-its-subsimplex representative with a full orbit must be accepted, for every type."""
        rng = np.random.default_rng(1)
        for d in (2, 3):
            for o in orbit_types(d):
                support = np.any(o.A != 0, axis=1)
                prob = Problem.__new__(Problem)
                prob.orbits = [o]
                n = 0
                while o.nparams and n < 200:
                    t = rng.uniform(0, 1, o.nparams)
                    if o.rep(t)[support].min() < 1e-3 or len(o.points(t)) != o.size:
                        continue
                    n += 1
                    self.assertTrue(o.check(canonicalize(prob, t)), (d, o.name, t))


if __name__ == "__main__":
    unittest.main()

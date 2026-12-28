"""Projection checks for certify_space.py. Run python src/certify_space_test.py."""
import unittest

import flint
from flint import arb, arb_mat
import numpy as np

from certify_space import arbm, project


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, flint.ctx, "prec", flint.ctx.prec)
        flint.ctx.prec = 256

    def test_nearly_parallel_rows(self):
        # Their difference is 2u times f, so the exact projection is zero.
        t, u = 2.**-27, 7 * 2.**-56
        B = arbm(np.array([[1, t, t, u], [1, t, t, -u]]))
        f = np.array([0., 0., 0., 1.])
        z, shift = project(B, f, "test")
        for i in range(4):
            self.assertTrue(z[i, 0].is_finite() and z[i, 0].contains(0))
        self.assertGreaterEqual(shift, 1.)

    def test_shift_rounds_outwards(self):
        # (1+t)/(1+t^2) exceeds 1 but rounds to 1 in binary64.
        t = arb(2)**-54
        z, shift = project(arb_mat([[1, t]]), np.ones(2), "test")
        correction = (1 + t) / (1 + t*t)
        self.assertTrue(z[0, 0].overlaps(1 - correction))
        self.assertGreaterEqual(arb(shift), correction)
        self.assertEqual(shift, np.nextafter(1., np.inf))

    def test_subnormal_shift(self):
        # The exact correction is half the smallest positive binary64 number.
        tiny = 2.**-1074
        z, shift = project(arb_mat([[1, 1]]), np.array([tiny, 0.]), "test")
        self.assertTrue(z[0, 0].contains(arb(tiny) / 2))
        self.assertEqual(shift, tiny)

    def test_singular_member_of_box(self):
        # The midpoint is invertible, but the second row can equal the first.
        with self.assertRaises(SystemExit):
            project(arb_mat([[1, 0], [1, arb(1, 1)]]), np.ones(2), "test")

    def test_dependent_constraints(self):
        with self.assertRaises(SystemExit):
            project(arb_mat([[1, 0], [1, 0]]), np.ones(2), "test")


if __name__ == "__main__":
    unittest.main()

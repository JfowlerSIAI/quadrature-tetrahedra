"""Exact checks for enriched tetrahedra. Run with python src/unisolvence_test.py."""

from fractions import Fraction
from itertools import combinations, combinations_with_replacement, permutations, product
from math import prod
import unittest

import numpy as np

from mlcore import Space, face_space
from mlsearch import unisolvence


def generators(pm, x):
    """Evaluate P_p and bubble multiples directly, eliminating the last coordinate."""
    def polynomials(degree):
        factors = (Fraction(1),) + x[:-1]
        return [prod(m) for m in combinations_with_replacement(factors, degree)]

    row = polynomials(pm[0])
    face = polynomials(pm[2] - 3)
    for triple in combinations(x, 3):
        row.extend(prod(triple) * v for v in face)
    if len(x) == 4:
        row.extend(prod(x) * v for v in polynomials(pm[3] - 4))
    return row


def exact_rank(pm, points):
    """Row reduction over the rationals, independent of the selected space basis."""
    pivots = {}
    for point in points:
        row = generators(pm, point)
        for j, pivot in pivots.items():
            if row[j]:
                row = [a - row[j] * b for a, b in zip(row, pivot)]
        for j, value in enumerate(row):
            if value:
                pivots[j] = [a / value for a in row]
                break
    return len(pivots)


def orbit(rep):
    return sorted(set(permutations(tuple(Fraction(a, sum(rep)) for a in rep))))


class UnisolvenceTest(unittest.TestCase):
    def test_dimensions(self):
        for pm, dims in [((3, 3, 4, 5), (32, 12)), ((3, 3, 5, 6), (50, 15))]:
            space = Space(3, pm)
            for u, d, dim in zip((space, face_space(space)), (3, 2), dims):
                with self.subTest(pm=pm, d=d):
                    # The degree-D simplex lattice determines every polynomial of degree <= D.
                    D = pm[d]
                    lattice = (tuple(Fraction(a, D) for a in t)
                               for t in product(range(D + 1), repeat=d + 1) if sum(t) == D)
                    self.assertEqual(exact_rank(pm, lattice), dim)
                    self.assertEqual(u.dim, dim)

    def check_nodes(self, pm, extras, ranks):
        reps = [(1, 0, 0, 0), (1, 2, 0, 0), (1, 1, 2, 0)] + extras
        nodes = [x for rep in reps for x in orbit(rep)]
        self.assertEqual(len(set(nodes)), len(nodes))
        face = [x[:-1] for x in nodes if x[-1] == 0]
        space = Space(3, pm)
        for u, points, rank in zip((space, face_space(space)), (nodes, face), ranks):
            with self.subTest(pm=pm, dim=u.dim, rank=rank):
                self.assertEqual(len(points), u.dim)
                self.assertEqual(exact_rank(pm, points), rank)
                X = np.array(points, dtype=float)
                self.assertEqual(np.linalg.matrix_rank(u.eval_basis(X)), rank)
                ratio = unisolvence(u, X)
                if rank == u.dim:
                    self.assertGreater(ratio, 1e-10)
                else:
                    self.assertLess(ratio, 1e-13)
                self.assertEqual(unisolvence(u, X[:-1]), 0.0)

    def test_cubic(self):
        self.check_nodes((3, 3, 4, 5), [(1, 1, 1, 2)], (32, 12))

    def test_face_orbits(self):
        interior = [(1, 1, 1, 5), (1, 1, 3, 3)]
        self.check_nodes((3, 3, 5, 6), [(1, 1, 4, 0)] + interior, (50, 15))
        # Both face orbits now have sum(x_i**2) = 3/8. Multiplying the
        # vanishing quadratic by the face bubble loses one rank per face.
        self.check_nodes((3, 3, 5, 6), [(5, 5, 2, 0)] + interior, (46, 14))


if __name__ == '__main__':
    unittest.main()

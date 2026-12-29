"""Optimizer score and point agreement. Run python src/spaceopt_test.py."""
import unittest

import numpy as np

from spaceopt import evolve


class FixedSteps:
    def standard_normal(self, shape):
        assert shape == (4, 1)
        return np.array([[-2.], [-1.], [1.], [3.]])


class EvolveTests(unittest.TestCase):
    def test_checkpoint_and_result_keep_the_evaluated_winner(self):
        # The candidates are 0, 1, 3, 5. The new mean and step size both
        # differ from the ones that generated the population.
        def objective(x):
            return float(x @ x)

        for pmap in (None, lambda f, xs: list(map(f, xs))):
            with self.subTest(mapped=pmap is not None):
                records = []

                def log(i, value, sigma, x):
                    records.append((x.copy(), value))

                result = evolve(objective, np.array([2.]), 1., 1, FixedSteps(),
                                lam=4, log=log, pmap=pmap)
                self.assertEqual(len(records), 1)
                for x, value in [*records, result]:
                    np.testing.assert_array_equal(x, [0.])
                    self.assertEqual(value, objective(x))


if __name__ == "__main__":
    unittest.main()

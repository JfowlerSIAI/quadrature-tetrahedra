"""Vertex requirement in F33. Run python src/certify_freespace_test.py."""
import unittest

import flint

from certify_freespace import certify


class VertexTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, flint.ctx, "prec", flint.ctx.prec)

    def test_three_nodes_per_edge_do_not_replace_vertices(self):
        # Each edge has nodes at 1/4, 1/2 and 3/4. The centroid completes
        # a positive degree-two rule, but no vertex is a node.
        result = certify([
            ("Em", "0.025", (0.5, 0.5, 0, 0)),
            ("Ep", "0.025", (0.25, 0.75, 0, 0)),
            ("I1", "0.55", (0.25,) * 4),
        ], 2)
        self.assertEqual(result["nodes_per_closed_edge"], 3)
        for key in ("positive", "distinct", "krawczyk", "face_Pp_injective", "cell_Pp_injective"):
            self.assertTrue(result[key], key)
        self.assertFalse(result["proven"])

    def test_vertices_midpoints_and_centroid(self):
        result = certify([
            ("V", "0.025", (1, 0, 0, 0)),
            ("Em", "0.05", (0.5, 0.5, 0, 0)),
            ("I1", "0.60", (0.25,) * 4),
        ], 2)
        self.assertEqual(result["nodes_per_closed_edge"], 3)
        self.assertTrue(result["proven"])


if __name__ == "__main__":
    unittest.main()

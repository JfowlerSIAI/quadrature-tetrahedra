"""Pass/fail logic of certificate_recheck.py. Run python src/certificate_recheck_test.py."""
import unittest

from certificate_recheck import failures

CERT = {"krawczyk_inside": True, "coordinates_positive": True, "min_weight_lower": "1/100", "radius": "1e-30"}
UNI = {"unisolvent": True, "face_unisolvent": True, "norm_U": 1e-9, "norm_face": 1e-12, "radius": "1e-30"}


class FailuresTests(unittest.TestCase):
    def test_good_element_passes(self):
        self.assertEqual(failures(CERT, UNI), [])
        self.assertEqual(failures(CERT, UNI, dict(CERT), dict(UNI)), [])

    def test_each_failed_condition_is_reported(self):
        for change in ({"krawczyk_inside": False}, {"coordinates_positive": False},
                       {"min_weight_lower": "-1/100"}, {"min_weight_lower": "0"}):
            self.assertEqual(len(failures({**CERT, **change}, UNI)), 1, change)
        for change in ({"unisolvent": False}, {"face_unisolvent": False}, {"norm_U": 1.5}, {"norm_face": 1.0}):
            self.assertEqual(len(failures(CERT, {**UNI, **change})), 1, change)

    def test_disagreement_with_the_record_fails(self):
        for change in ({"krawczyk_inside": False}, {"min_weight_lower": "1/101"}):
            self.assertEqual(len(failures(CERT, UNI, {**CERT, **change}, UNI)), 1, change)
        self.assertEqual(len(failures(CERT, UNI, CERT, {**UNI, "face_unisolvent": False})), 1)

    def test_what_may_differ(self):
        # another box radius gives another weight bound; the norms are BLAS-dependent roundoff
        self.assertEqual(failures(CERT, UNI, {**CERT, "radius": "1e-25", "min_weight_lower": "1/101"},
                                  {**UNI, "norm_U": 3e-9}), [])


if __name__ == "__main__":
    unittest.main()

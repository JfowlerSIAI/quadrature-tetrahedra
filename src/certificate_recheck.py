"""Reproducibility check of the recorded element certificates.

Standing assignment #1 ("vet the code for errors ... read it as an independent reviewer") asks for the proofs to
be re-run, not trusted from the stored result files. For every element with a stored high-precision point
(results/elements/*-hiprec.json) this re-runs the repository's own two proofs from that point and its
space/pattern header:

  * existence, positive weights, positive coordinates -- src/certify.py (a Krawczyk test), and
  * unisolvence of the space U and of the face trace -- src/certify_uni.py.

An error in those two scripts would not show here; quadrature_exactness.py does not use them. Nothing stored is
changed. An element passes only if
  * the Krawczyk box is strictly inside, the lower bound of the smallest weight is > 0, and all coordinates are > 0;
  * both generalized Vandermondes are proven nonsingular (norm < 1); and
  * each recorded *-certificate.json / *-unisolvence-certificate.json, if there is one, agrees: the same verdicts
    and, at the same radius, exactly the same lower bound of the weights. The two norms are float roundoff and
    depend on the BLAS build, so they are printed but not compared.

Runs no search. About 1-5 s per degree-4/5 element and a few minutes for each degree-6 one (exact rational interval
arithmetic on a 238-311 row Vandermonde); --workers runs several elements at once.

    python src/certificate_recheck.py [--select ML5n115,ML6n272] [--radius 1e-30] [--workers 4]
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def resolve_source(root, source):
    """The hiprec 'source' is a log artifact like '../results/p5_n115.jsonl'; the file
    itself lives at results/<file> from the repo root."""
    rel = source
    while rel.startswith("../") or rel.startswith("./"):
        rel = rel[3:]
    rel = rel.lstrip("/")
    return os.path.normpath(os.path.join(root, rel))


def run(script, source, hp_path, radius, tmp):
    out = os.path.join(tmp, os.path.basename(script) + ".json")
    try:
        proc = subprocess.run(
            [sys.executable, os.path.join(HERE, script), source, hp_path, "--radius", radius, "--out", out],
            capture_output=True, text=True, timeout=1800,
        )
    except subprocess.TimeoutExpired:
        return None, f"{script} timed out after 1800s"
    if proc.returncode != 0 or not os.path.exists(out):
        return None, proc.stderr.strip() or proc.stdout.strip()
    return json.load(open(out, encoding="utf-8")), None


def load(path):
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None


def compare(fresh, recorded, flags, exact=()):
    """Names of the fields in which a fresh certificate differs from the recorded one."""
    diff = [k for k in flags if recorded.get(k) != fresh.get(k)]
    if Fraction(recorded["radius"]) == Fraction(fresh["radius"]):  # the bounds depend on the box
        diff += [k for k in exact if Fraction(recorded[k]) != Fraction(fresh[k])]
    return diff


def failures(cert, uni, rec_cert=None, rec_uni=None):
    """Reasons why an element does not pass (empty: it passes)."""
    bad = []
    if cert.get("krawczyk_inside") is not True:
        bad.append("existence")
    if not Fraction(cert["min_weight_lower"]) > 0:
        bad.append("weights")
    if cert.get("coordinates_positive") is not True:
        bad.append("coordinates")
    if not (uni.get("unisolvent") is True and uni["norm_U"] < 1):
        bad.append("unisolvence of U")
    if not (uni.get("face_unisolvent") is True and uni["norm_face"] < 1):
        bad.append("unisolvence of the face trace")
    if rec_cert is not None:
        bad += [f"recorded {k} differs" for k in
                compare(cert, rec_cert, ("krawczyk_inside", "coordinates_positive"), ("min_weight_lower",))]
    if rec_uni is not None:
        bad += [f"recorded {k} differs" for k in compare(uni, rec_uni, ("unisolvent", "face_unisolvent"))]
    return bad


def check_element(hp_path, radius):
    """(element, summary line, passed)"""
    el = os.path.basename(hp_path)[: -len("-hiprec.json")]
    source = resolve_source(ROOT, load(hp_path).get("source", ""))
    if not os.path.isfile(source):
        return el, f"source missing: {source}", False
    with tempfile.TemporaryDirectory(prefix="cert_recheck_") as tmp:
        cert, err = run("certify.py", source, hp_path, radius, tmp)
        if cert is None:
            return el, f"certify.py failed: {err}", False
        uni, err = run("certify_uni.py", source, hp_path, radius, tmp)
        if uni is None:
            return el, f"certify_uni.py failed: {err}", False
    stem = os.path.join(os.path.dirname(hp_path), el)
    rec_cert, rec_uni = load(stem + "-certificate.json"), load(stem + "-unisolvence-certificate.json")
    bad = failures(cert, uni, rec_cert, rec_uni)
    found = "+".join(n for n, r in (("cert", rec_cert), ("uni", rec_uni)) if r is not None) or "none"
    line = (f"{float(Fraction(cert['min_weight_lower'])):11.4e} {uni['norm_U']:9.1e} {uni['norm_face']:9.1e}  "
            f"{found:9s} " + ("PASS" if not bad else "FAIL: " + ", ".join(bad)))
    return el, line, not bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--select", help="comma-separated element names, e.g. ML5n115,ML6n272")
    ap.add_argument("--radius", default="1e-30")
    ap.add_argument("--workers", type=int, default=1, help="elements checked at the same time")
    a = ap.parse_args()

    hiprecs = sorted(glob.glob(os.path.join(ROOT, "results", "elements", "*-hiprec.json")))
    if a.select:
        want = {s.strip() for s in a.select.split(",") if s.strip()}
        hiprecs = [h for h in hiprecs if os.path.basename(h)[: -len("-hiprec.json")] in want]
        if len(hiprecs) != len(want):
            sys.exit("unknown element in --select")
    if not hiprecs:
        sys.exit("no elements found")

    print(f"{'element':16s} {'min weight':>11s} {'norm U':>9s} {'norm face':>9s}  {'recorded':9s} result", flush=True)
    ok_all = True
    with ThreadPoolExecutor(a.workers) as ex:  # the work is done in subprocesses
        for el, line, ok in ex.map(lambda h: check_element(h, a.radius), hiprecs):
            ok_all = ok_all and ok
            print(f"{el:16s} {line}", flush=True)
    print()
    if ok_all:
        print(f"ALL {len(hiprecs)} PASS: existence, positive weights and coordinates, unisolvence of U and of the "
              f"face trace, and agreement with the recorded certificates.")
    else:
        print("SOME CERTIFICATES FAILED, DISAGREE OR COULD NOT BE RE-RUN. See the lines above.")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()

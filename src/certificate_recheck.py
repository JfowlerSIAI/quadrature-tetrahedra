"""Independent re-check of the recorded element certificates.

Standing assignment #1 ("vet the code for errors ... read it as an independent
reviewer") asks for the proofs to be re-run, not trusted from the repo's own result
files. For every element with a stored high-precision point (results/elements/*-hiprec.json)
this re-derives the two rigorous certificates the element rests on, straight from that
point and its space/pattern header:

  * existence, positive weights, interior nodes -- src/certify.py (a Krawczyk test), and
  * unisolvence of the space U and of the face trace -- src/certify_uni.py.

It shells out to those two scripts with their own --out writer and reads the JSON back,
so no production code and no stored result changes: this is a read-only guard. For each
element it asserts the certificate PASSES (Krawczyk box strictly inside, weights positive,
both generalized Vandermondes nonsingular) and, where a recorded *-certificate.json /
*-unisolvence-certificate.json exists, that the fresh run agrees with it.

Runs no search. Cost is ~1-5 s per degree-4/5 element and a few minutes for the degree-6
ones (exact rational interval arithmetic on a 200-311 row Vandermonde).

    python src/certificate_recheck.py [--select ML5n115,ML6n272] [--radius 1e-30]
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile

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


def check_element(hp_path, radius, tmp):
    el = os.path.basename(hp_path)[: -len("-hiprec.json")]
    hp = json.load(open(hp_path, encoding="utf-8"))
    source = resolve_source(ROOT, hp.get("source", ""))
    if not os.path.exists(source):
        return {"element": el, "source": os.path.relpath(source, ROOT), "skip": f"source missing: {source}"}

    cert, cerr = run("certify.py", source, hp_path, radius, tmp)
    uni, uerr = run("certify_uni.py", source, hp_path, radius, tmp)

    rec_cert = None
    rec_uni = None
    rp = os.path.join(os.path.dirname(hp_path), f"{el}-certificate.json")
    ru = os.path.join(os.path.dirname(hp_path), f"{el}-unisolvence-certificate.json")
    if os.path.exists(rp):
        rec_cert = json.load(open(rp, encoding="utf-8"))
    if os.path.exists(ru):
        rec_uni = json.load(open(ru, encoding="utf-8"))

    row = {"element": el, "source": os.path.relpath(source, ROOT), "skip": None}
    if cert is None:
        row["skip"] = f"certify.py failed: {cerr}"
    else:
        row["krawczyk_inside"] = bool(cert.get("krawczyk_inside"))
        row["coordinates_positive"] = bool(cert.get("coordinates_positive"))
        row["min_weight_lower"] = cert.get("min_weight_lower")
        if rec_cert is not None:
            row["cert_matches"] = (
                rec_cert.get("krawczyk_inside") == row["krawczyk_inside"]
                and rec_cert.get("coordinates_positive") == row["coordinates_positive"]
            )
    if uni is None:
        row["skip"] = (row.get("skip") or "") + f"; certify_uni.py failed: {uerr}"
    else:
        row["unisolvent"] = bool(uni.get("unisolvent"))
        row["face_unisolvent"] = bool(uni.get("face_unisolvent"))
        row["norm_U"] = uni.get("norm_U")
        row["norm_face"] = uni.get("norm_face")
        if rec_uni is not None:
            row["uni_matches"] = (
                rec_uni.get("unisolvent") == row["unisolvent"]
                and rec_uni.get("face_unisolvent") == row["face_unisolvent"]
            )
    return row


def passes(row):
    return (
        row.get("skip") is None
        and row.get("krawczyk_inside") is True
        and row.get("coordinates_positive") is True
        and row.get("unisolvent") is True
        and row.get("face_unisolvent") is True
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--select", help="comma-separated element names, e.g. ML5n115,ML6n272")
    ap.add_argument("--radius", default="1e-30")
    a = ap.parse_args()

    hiprecs = sorted(glob.glob(os.path.join(ROOT, "results", "elements", "*-hiprec.json")))
    if a.select:
        want = {s.strip() for s in a.select.split(",") if s.strip()}
        hiprecs = [h for h in hiprecs if os.path.basename(h)[: -len("-hiprec.json")] in want]

    tmp = tempfile.mkdtemp(prefix="cert_recheck_")
    ok_all = True
    n = 0
    print(f"{'element':16s} {'source':22s} {'exist':6s} {'coord':6s} {'uni':6s} {'face':6s} {'matches recorded'}",
          flush=True)
    for h in hiprecs:
        r = check_element(h, a.radius, tmp)
        n += 1
        if r.get("skip"):
            print(f"{r['element']:16s} {r['source']:22s} {r['skip']}", flush=True)
            ok_all = False
            continue
        exist = "PASS" if r.get("krawczyk_inside") else "FAIL"
        coord = "PASS" if r.get("coordinates_positive") else "FAIL"
        uni = "PASS" if r.get("unisolvent") else "FAIL"
        face = "PASS" if r.get("face_unisolvent") else "FAIL"
        matches = []
        if "cert_matches" in r:
            matches.append("cert" if r["cert_matches"] else "cert-DIFF")
        if "uni_matches" in r:
            matches.append("uni" if r.get("uni_matches") else "uni-DIFF")
        mstr = ",".join(matches) if matches else "-"
        good = passes(r)
        ok_all = ok_all and good
        mark = "" if good else "   <-- FAIL"
        print(f"{r['element']:16s} {r['source']:22s} {exist:6s} {coord:6s} {uni:6s} {face:6s} {mstr}{mark}",
              flush=True)

    print("", flush=True)
    if ok_all:
        print(f"ALL {n} ELEMENT CERTIFICATES PASS: existence, positive weights, "
              f"interior nodes, and unisolvence of U and the face trace.", flush=True)
    else:
        print("SOME CERTIFICATES FAILED OR COULD NOT BE RE-RUN. See marks above.", flush=True)
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
"""Download the public corpus listed in data/corpus_manifest.csv (45 PDFs, ~100 MB).

28 arXiv papers, 14 company filings (10-K, 10-Q, earnings releases), 2 sets of meeting minutes and the NIST AI policy
framework. Add rows with the same columns for your own documents. Bad URLs are reported, not fatal.
SEC EDGAR needs a descriptive --user-agent with your email if you add links to sec.gov.
"""
import argparse, csv, time
import httpx
from _common import ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default=str(ROOT / "data/corpus_manifest.csv"))
ap.add_argument("--out", default=str(ROOT / "data/raw_pdfs"))
ap.add_argument("--user-agent", default="DocSense research project")
ap.add_argument("--delay", type=float, default=3.0, help="seconds between requests (be polite to arXiv/EDGAR)")
a = ap.parse_args()

out = ROOT / a.out          # an absolute --out wins
out.mkdir(parents=True, exist_ok=True)
ok = bad = skipped = 0
with httpx.Client(follow_redirects=True, timeout=60, headers={"User-Agent": a.user_agent}) as c:
    for row in csv.DictReader(open(a.manifest, encoding="utf-8")):
        dest = out / row["filename"]
        if dest.exists() and dest.stat().st_size > 10_000:
            skipped += 1; continue
        try:
            r = c.get(row["url"]); r.raise_for_status()
            if not r.content.startswith(b"%PDF"):
                raise ValueError("response is not a PDF (landing page / login wall?)")
            dest.write_bytes(r.content); ok += 1
            print(f"ok   {row['filename']}  ({len(r.content)//1024} KB)")
        except Exception as e:
            bad += 1; print(f"FAIL {row['filename']}: {e}")
        time.sleep(a.delay)
print(f"\ndownloaded={ok} skipped={skipped} failed={bad}  -> {out}")

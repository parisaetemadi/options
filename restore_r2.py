"""
Restore data/ from the Cloudflare R2 backup that backup_r2.py writes.

- The big panels (data/databento/*, data/massive/bars) are gitignored, so a fresh clone has no
  quotes to backtest on. They live in the R2 bucket `options-data`; this pulls them back.
- Takes key prefixes as arguments, so a session can fetch only what it needs:
    python restore_r2.py data/databento/quotes data/databento/underlying.csv
  With no arguments it restores everything in the bucket.
- Skips any file already on disk with the same size, so it is safe to re-run.
- Needs in .env or the environment: R2_ENDPOINT, R2_ACCESS_KEY_ID, and either R2_SECRET_ACCESS_KEY or R2_TOKEN_VALUE
  (R2's S3 secret is the SHA-256 of the API token's value, which is what the dashboard shows once).
"""
import hashlib
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
from botocore.config import Config

ROOT = Path(__file__).parent
BUCKET = "options-data"
THREADS = 24


def env():
    f = ROOT / ".env"
    lines = f.read_text().splitlines() if f.exists() else []
    return dict(os.environ) | dict(l.split("=", 1) for l in lines if "=" in l and not l.startswith("#"))


def client(e):
    secret = e.get("R2_SECRET_ACCESS_KEY") or \
        hashlib.sha256(e["R2_TOKEN_VALUE"].strip().encode()).hexdigest()
    return boto3.client("s3", endpoint_url=e["R2_ENDPOINT"].strip(), region_name="auto",
                        aws_access_key_id=e["R2_ACCESS_KEY_ID"].strip(),
                        aws_secret_access_key=secret,
                        config=Config(max_pool_connections=THREADS + 8,
                                      retries={"max_attempts": 5, "mode": "standard"}))


def listing(s3, prefixes):
    out = []
    for pre in prefixes or [""]:
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=pre):
            out += [(o["Key"], o["Size"]) for o in page.get("Contents", [])]
    return out


def main(prefixes):
    e = env()
    s3 = client(e)
    keys = listing(s3, prefixes)
    todo = [(k, n) for k, n in keys
            if not ((ROOT / k).exists() and (ROOT / k).stat().st_size == n)]
    print(f"{len(keys):,} objects in bucket ({sum(n for _, n in keys) / 1e6:,.0f} MB); "
          f"{len(todo):,} missing locally ({sum(n for _, n in todo) / 1e6:,.0f} MB)", flush=True)
    if not todo:
        return
    tl, done, lock = threading.local(), [0], threading.Lock()

    def get(item):
        k, _ = item
        c = getattr(tl, "c", None)
        if c is None:
            c = tl.c = client(e)
        p = ROOT / k
        p.parent.mkdir(parents=True, exist_ok=True)
        c.download_file(BUCKET, k, str(p))
        with lock:
            done[0] += 1
            if done[0] % 2000 == 0:
                print(f"  {done[0]:,}/{len(todo):,}", flush=True)

    with ThreadPoolExecutor(THREADS) as ex:
        list(ex.map(get, todo))
    print(f"restored {done[0]:,} files", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])

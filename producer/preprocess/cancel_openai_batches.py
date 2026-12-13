#!/usr/bin/env python3
"""Cancel all in-flight OpenAI Batch-API jobs (validating / in_progress / finalizing).

`scancel`-ing the SLURM job only kills the local submit/poll process — the batches keep
running (and billing) on OpenAI's servers. Run this to actually stop them and not waste.

    producer cancel-openai-batches            # DEFAULT: just list in-flight batches (safe)
    producer cancel-openai-batches --clean    # actually cancel them
"""
import argparse
from pathlib import Path

LIVE = {"validating", "in_progress", "finalizing"}
HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
FRAMEWORK_ROOT = PROJECT_ROOT.parent


def load_key(env_path):
    for line in Path(env_path).read_text(encoding="utf-8").splitlines():
        if line.startswith("OPENAI_API_KEY"):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit(f"OPENAI_API_KEY not found in {env_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env-file", default=str(FRAMEWORK_ROOT / ".env"), help="file holding OPENAI_API_KEY")
    ap.add_argument("--clean", action="store_true", help="actually cancel the in-flight batches (default is a safe list-only dry run)")
    ap.add_argument("--limit", type=int, default=100, help="how many recent batches to scan")
    args = ap.parse_args()

    from openai import OpenAI
    client = OpenAI(api_key=load_key(args.env_file))

    live = [b for b in client.batches.list(limit=args.limit) if b.status in LIVE]
    if not live:
        print("no in-flight batches.")
        return
    print(f"{len(live)} in-flight batch(es):")
    for b in live:
        rc = b.request_counts
        print(f"  {b.id} {b.status} completed={rc.completed}/{rc.total} failed={rc.failed}")
    if not args.clean:
        print("(dry run — pass --clean to actually cancel these)")
        return
    for b in live:
        r = client.batches.cancel(b.id)
        print(f"  cancel {b.id}: {b.status} -> {r.status}")
    print(f"requested cancel on {len(live)} batch(es) (cancelling -> cancelled).")


if __name__ == "__main__":
    main()

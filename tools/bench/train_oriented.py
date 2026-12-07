#!/usr/bin/env python3
"""Train the matched PEN ablations on one corpus; keep exact commands/logs.

Training jobs can run concurrently. Run timing and matches only after this
command has finished. All architectures use the same RD inputs.
"""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
import time

KINDS = ("pooled32", "pooled-raw32", "oriented32", "oriented64", "oriented64-skip", "oriented64-w2-8", "oriented128", "oriented128-w2-8", "local-oriented64", "local-oriented64-w2-8", "local-oriented64-w2-16", "local-oriented128-w2-8", "local-pairwise64", "pairwise64", "pairwise64-skip", "direct64", "direct128-pw", "legacy32")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trainer", type=Path, default=Path("target-native/release/deft-reversi-train"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stones", default="12..=63")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--schedule-epochs", type=int)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--cpus", default="4,6")
    parser.add_argument("--no-linear", action="store_true")
    parser.add_argument("--kinds", nargs="+", choices=KINDS, default=KINDS)
    args = parser.parse_args()
    if args.limit and "legacy32" in args.kinds:
        parser.error("legacy --limit samples randomly while train-oriented uses a prefix; prepare one bounded RD corpus first, then omit --limit")
    cpus = [c.strip() for c in args.cpus.split(",") if c.strip()]
    args.out.mkdir(parents=True, exist_ok=True)

    def train(kind, cpu):
        directory = args.out / kind
        directory.mkdir(parents=True, exist_ok=True)
        cmd = ["taskset", "-c", str(cpu), str(args.trainer), "train" if kind == "legacy32" else "train-oriented",
               "--data", str(args.data), "--work", str(directory / "work"), "--out", str(directory / "model.dpr2"),
               "--epochs", str(args.epochs), "--stones", args.stones, "--seed", "1"]
        if kind == "legacy32":
            cmd += ["--pen", "--lr", "0.3", "--pen-lr", "0.03", "--pen-dense-lr", "0.0003", "--threads", str(args.threads)]
        else:
            cmd += ["--architecture", kind, "--linear-lr", "0.3", "--embedding-lr", "0.03", "--dense-lr", "0.0003", "--threads", str(args.threads)]
            if args.schedule_epochs:
                cmd += ["--schedule-epochs", str(args.schedule_epochs)]
            if args.no_linear:
                cmd += ["--no-linear"]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        (directory / "command.json").write_text(json.dumps(cmd, indent=2) + "\n")
        start = time.monotonic()
        with (directory / "train.log").open("a") as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
        model = directory / "model.dpr2"
        result = {"kind": kind, "seconds": time.monotonic() - start, "sha256": hashlib.sha256(model.read_bytes()).hexdigest(), "bytes": model.stat().st_size}
        (directory / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        return result

    # Each worker owns one CPU and trains its assigned subsequence in order.
    def worker(cpu, kinds):
        return [train(kind, cpu) for kind in kinds]

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(cpus)) as pool:
        futures = [pool.submit(worker, cpu, args.kinds[i::len(cpus)]) for i, cpu in enumerate(cpus)]
        results = [result for f in futures for result in f.result()]
    (args.out / "training.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

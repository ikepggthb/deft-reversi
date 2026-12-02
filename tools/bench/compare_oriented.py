#!/usr/bin/env python3
"""Calibrate and compare completed PEN ablations, using CLI measurements.

Calibration uses the existing trainer and is limited to two physical CPUs by
default. Timing and XOT matches run sequentially on one CPU, after calibration.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess

from train_oriented import KINDS


def run(cmd, out, env=None):
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(out.suffix + ".command.json").write_text(json.dumps({"argv": [str(s) for s in cmd], "env": env or {}}, indent=2) + "\n")
    environment = os.environ.copy()
    for key, value in (env or {}).items():
        if value is None:
            environment.pop(key, None)
        else:
            environment[key] = value
    with out.open("w") as log:
        subprocess.run([str(s) for s in cmd], stdout=log, stderr=subprocess.STDOUT, env=environment, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cli", type=Path, default=Path("target-native/release/deft-reversi-cli"))
    parser.add_argument("--trainer", type=Path, default=Path("target-native/release/deft-reversi-train"))
    parser.add_argument("--release-model", type=Path)
    parser.add_argument("--xot", type=Path, required=True)
    parser.add_argument("--xot-first", type=int, default=3000)
    parser.add_argument("--openings", type=int, default=48)
    parser.add_argument("--cpus", default="4,6")
    parser.add_argument("--positions", type=int, default=64)
    parser.add_argument("--max-depth", type=int, default=10)
    parser.add_argument("--exact-empties", default="12..=22")
    parser.add_argument("--calibration-fusion", action="store_true", help="calibrate one model at a time, two CPUs sharing a bounded partial fusion table")
    parser.add_argument("--stage", choices=("all", "calibrate", "measure"), default="all")
    parser.add_argument("--wide-positions", type=Path, help="broader held-out OBF for measuring fusion beyond the small hot working set")
    args = parser.parse_args()
    cpus = [int(c) for c in args.cpus.split(",")]
    models = {name: args.models / name / "model.dpr2" for name in KINDS}
    if args.release_model:
        models["release-v4"] = args.release_model
    args.out.mkdir(parents=True, exist_ok=True)
    for path in models.values():
        if not path.exists():
            parser.error(f"model missing: {path}; finish training first")
    manifest = {"models": {name: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for name, path in models.items()}, "release_calibration": "bundled official calibration", "xot_sha256": hashlib.sha256(args.xot.read_bytes()).hexdigest(), "wide_sha256": hashlib.sha256(args.wide_positions.read_bytes()).hexdigest() if args.wide_positions else None, "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}
    manifest_path = args.out / f"manifest-{args.stage}.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        parser.error("comparison models/settings changed; use a new --out directory")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    if args.stage in ("all", "calibrate"):
        names = [name for name in models if name != "release-v4"]
        def worker(cpu, names, threads=1):
            for name in names:
                destination = args.out / name / "mpc"
                cmd = ["taskset", "-c", cpu, args.trainer, "mpc", "--model", models[name], "--data", args.data, "--out", destination, "--positions", args.positions, "--max-depth", args.max_depth, "--exact-empties", args.exact_empties, "--threads", threads]
                if args.calibration_fusion and name in ("oriented32", "oriented64", "pairwise64"):
                    cmd += ["--fused-phases", ",".join(str(p) for p in range(18, 48)), "--fused-mib", "2304"]
                run(cmd, args.out / name / "mpc.log")
        if args.calibration_fusion:
            worker(",".join(str(c) for c in cpus), names, len(cpus))
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(cpus)) as pool:
                jobs = [pool.submit(worker, cpu, names[i::len(cpus)]) for i, cpu in enumerate(cpus)]
                for job in jobs:
                    job.result()

    if args.stage in ("all", "measure"):
        packed = {}
        for name in models:
            if name == "release-v4":
                packed[name] = manifest["models"][name]["sha256"]
                continue
            directory = args.out / name / "mpc"
            lines = (directory / "positions.tsv").read_text().splitlines()
            if f"model_sha256={manifest['models'][name]['sha256']}" not in lines[0].split():
                parser.error(f"MPC calibration belongs to different weights: {name}")
            bounds = args.exact_empties.replace("..=", "..").split("..")
            expected_settings = {f"max_depth={args.max_depth}", f"exact_empties={bounds[0]}..={bounds[-1]}"}
            if not expected_settings.issubset(set(lines[0].split())):
                parser.error(f"MPC calibration settings differ: {name}")
            counts = {}
            for line in lines[2:]:
                key = int(line.split("\t")[0])
                counts.setdefault(key, set()).add(int(line.split("\t")[1]))
            if set(counts) != set(range(12, 53)) or any(counts.get(e, set()) != set(range(args.positions)) for e in range(12, 53)):
                parser.error(f"incomplete MPC calibration: {name}")
            packed[name] = hashlib.sha256((directory / "model.dpr2").read_bytes()).hexdigest()
        (args.out / "calibrated-sha256.json").write_text(json.dumps(packed, indent=2) + "\n")
        # All matches and latency runs are sequential, never sharing CPUs with
        # other jobs from this script. Caller must also finish training first.
        eval_cmd = [args.trainer, "eval", "--data", args.data, "--split", "test", "--threads", "1"]
        for path in models.values():
            eval_cmd += ["--model", path]
        run(["taskset", "-c", cpus[0], *eval_cmd], args.out / "mae-test.txt")
        for name, path in models.items():
            run(["taskset", "-c", cpus[0], args.cli, "evaluate", "tools/bench/positions/mid150.obf", "--model", path, "--repeat", "1000"], args.out / name / "latency.txt")
        def scores(path):
            return [line for line in path.read_text().splitlines() if re.fullmatch(r"\d+\t-?\d+", line)]
        for name in ("oriented32", "oriented64", "pairwise64"):
            destination = args.out / name
            run(["taskset", "-c", cpus[0], args.cli, "evaluate", "tools/bench/positions/mid150.obf", "--model", models[name], "--repeat", "1000", "--fuse-pen", "--fused-mib", "256"], destination / "latency-fused.txt")
            if not scores(destination / "latency.txt") or scores(destination / "latency.txt") != scores(destination / "latency-fused.txt"):
                raise RuntimeError(f"fusion changed static scores: {name}")
            if args.wide_positions:
                for fused in (False, True):
                    cmd = ["taskset", "-c", cpus[0], args.cli, "evaluate", args.wide_positions, "--model", models[name], "--repeat", "10"]
                    if fused:
                        cmd += ["--fuse-pen", "--fused-mib", "1024"]
                    run(cmd, destination / ("latency-wide-fused.txt" if fused else "latency-wide.txt"))
                if not scores(destination / "latency-wide.txt") or scores(destination / "latency-wide.txt") != scores(destination / "latency-wide-fused.txt"):
                    raise RuntimeError(f"fusion changed held-out static scores: {name}")
        comparisons = [("oriented32", "pooled32"), ("oriented32", "pooled-raw32"), ("oriented64", "oriented32"), ("pairwise64", "oriented64"), ("pairwise64", "legacy32"), ("oriented64", "oriented64")]
        if "release-v4" in models:
            comparisons += [("pairwise64", "release-v4")]
        for first, second in comparisons:
            modes = ("time1-fused",) if first == second else ("depth5", "time1", "time1-fused")
            for mode in modes:
                engine_mode = mode.removesuffix("-fused")
                paths = models if engine_mode == "depth5" else {name: (models[name] if name == "release-v4" else args.out / name / "mpc/model.dpr2") for name in models}
                env = {"DEFT_MODEL": str(paths[first].resolve()), "OPP_MODEL": str(paths[second].resolve()), "DEFT_GTP": str(args.cli.resolve()), "OPP_GTP": str(args.cli.resolve()), "XOT": str(args.xot.resolve()), "XOT_FIRST": str(args.xot_first), "MATCH_CPUS": str(cpus[0]), "MATCH_THREADS": "1", "DEFT_ENDGAME": "", "DEFT_FUSED_PHASES": None, "DEFT_FUSED_MIB": None, "OPP_FUSED_PHASES": None, "OPP_FUSED_MIB": None}
                if mode.endswith("-fused"):
                    env.update(DEFT_FUSED_PHASES=",".join(str(p) for p in range(8, 48)), DEFT_FUSED_MIB="1280")
                    if second not in ("oriented32", "oriented64", "pairwise64") or first == second:
                        env["OPP_FUSED_PHASES"] = ""
                prefix = args.out / f"{first}-vs-{second}-{mode}"
                run(["python3", "tools/bench/match.py", "deft", engine_mode, args.openings, prefix.with_suffix(".tsv")], prefix.with_suffix(".txt"), env)
                rows = [line.split("\t") for line in prefix.with_suffix(".tsv").read_text().splitlines()[1:]]
                expected = {(str(i), color) for i in range(args.xot_first, args.xot_first + args.openings) for color in ("black", "white")}
                if len(rows) != len(expected) or {(r[0], r[1]) for r in rows} != expected:
                    raise RuntimeError(f"incomplete or duplicate color pairs in {prefix}")


if __name__ == "__main__":
    main()

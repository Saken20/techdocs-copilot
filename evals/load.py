"""Runs the Locust scenario headless at several user counts and stores ``runs/load.json``.

``python -m evals.load --host http://127.0.0.1:8765 [--users 1 10 50] [--duration 120]``
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from evals.run import EVALS_DIR, RUNS_DIR


def parse_stats(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        row = next(r for r in csv.DictReader(f) if r["Name"] == "Aggregated")

    def num(k: str) -> float | None:
        v = row.get(k, "")
        return float(v) if v not in ("", "N/A") else None

    return {
        "requests": int(row["Request Count"]),
        "failures": int(row["Failure Count"]),
        "p50_ms": num("50%"),
        "p95_ms": num("95%"),
        "max_ms": num("Max Response Time"),
        "rps": num("Requests/s"),
    }


def run_level(host: str, users: int, duration: int, out: Path) -> dict[str, Any]:
    prefix = out / f"load_u{users}"
    cmd = [
        sys.executable, "-m", "locust", "-f", str(EVALS_DIR / "locustfile.py"), "--headless",
        "-u", str(users), "-r", str(users), "-t", f"{duration}s", "--host", host,
        "--csv", str(prefix), "--only-summary", "--stop-timeout", "200",
    ]  # fmt: skip
    t0 = time.perf_counter()
    subprocess.run(cmd, check=False, capture_output=True)
    res = parse_stats(Path(f"{prefix}_stats.csv"))
    res.update(users=users, duration_s=duration, wall_s=round(time.perf_counter() - t0, 1))
    # completed answers per minute over the whole run, including the drain of in-flight requests
    ok = res["requests"] - res["failures"]
    res["answers_per_min"] = round(ok / res["wall_s"] * 60, 2)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="evals.load")
    ap.add_argument("--host", default="http://127.0.0.1:8000")
    ap.add_argument("--users", type=int, nargs="+", default=[1, 10, 50])
    ap.add_argument("--duration", type=int, default=120)
    args = ap.parse_args(argv)
    raw = RUNS_DIR / "load_csv"
    raw.mkdir(parents=True, exist_ok=True)
    levels = []
    for u in args.users:
        levels.append(run_level(args.host, u, args.duration, raw))
        sys.stdout.write(json.dumps(levels[-1]) + "\n")
    path = RUNS_DIR / "load.json"
    path.write_text(json.dumps({"host": args.host, "levels": levels}, indent=1), "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

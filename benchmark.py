"""Reproduce the tables. python benchmark.py --out results"""
import argparse
import csv
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from flight_environment import FlightEnvironment
from path_planner import TangentPlanner, NoPathError
from grid_baseline import grid_path, shortcut
from trajectory_generator import generate_trajectory
from metrics import closest, path_clearance, length, curve_stats

START, GOAL = (1., 2., 0.), (18., 18., 3.)
DENSITIES = (50, 100, 150, 200)


def timed(f, *args):
    begin = perf_counter_ns()
    result = f(*args)
    return result, (perf_counter_ns()-begin)/1.e6


def plan(env, pad=0.005):
    planner = TangentPlanner(env, START, GOAL, pad=pad)
    return planner, planner.plan()


def record(env, seed, detailed=False):
    row = {"count": len(env.cylinders), "seed": seed}
    if any(env.is_collide(q) for q in (START, GOAL)):
        return dict(row, status="invalid_endpoint")
    try:
        (p, path), row["path_ms"] = timed(plan, env)
    except NoPathError:
        return dict(row, status="no_path")
    tr, row["traj_ms"] = timed(generate_trajectory, path, env)
    row["combined_ms"] = row["path_ms"]+row["traj_ms"]
    row.update(status="ok", pts=len(path), initial=p.initial_count, active=len(p.active),
               rounds=p.rounds, path_length=length(path), path_clear=path_clearance(path, env),
               graph_length=p.graph_length, lower=p.lower_bound(), pad=p.used_pad)
    row.update(curve_stats(tr, env))
    plain = generate_trajectory(path, env, protect=False)
    row["plain_clear"] = closest(plain, env)[0]
    if detailed:
        row.update({"plain_"+k: v for k, v in curve_stats(plain, env).items()})
    assert row["path_clear"] > .2 and row["bound"] > .2
    assert row["clearance"]+1e-9 >= row["bound"] and row["error"] < 1e-8
    assert row["path_length"]+1e-9 >= row["lower"]
    try:
        raw, row["grid_ms"] = timed(grid_path, env, START, GOAL)
        short, extra = timed(shortcut, env, raw)
        row["short_ms"] = row["grid_ms"]+extra
        for key, pts in (("grid", raw), ("short", short)):
            row[key+"_pts"] = len(pts)
            row[key+"_length"] = length(pts)
            row[key+"_clear"] = path_clearance(pts, env)
            assert row[key+"_clear"] > .2
    except NoPathError:
        row["grid_status"] = "no_path"
    return row


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def benchmark(out, seeds=100, repeats=31):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    ref = FlightEnvironment(100, 42)
    for _ in range(3):
        record(ref, 42)
    timing = [record(ref, 42, True) for _ in range(repeats)]
    write_csv(out/"timing.csv", timing)
    print("100 cylinders, seed 42. Median and P95 (ms)")
    for key in ("path_ms", "traj_ms", "combined_ms", "grid_ms", "short_ms"):
        print(key, np.percentile([r[key] for r in timing], [50, 95]))
    sensitivity = []
    for extra in (.0001, .001, .002, .005, .010, .020):
        p, path = plan(ref, extra)
        tr = generate_trajectory(path, ref)
        sensitivity.append(dict(pad=extra, active=len(p.active), length=length(path),
                                graph=p.graph_length, path_clearance=path_clearance(path, ref),
                                **curve_stats(tr, ref)))
    write_csv(out/"margin.csv", sensitivity)
    all_rows = []
    for count in DENSITIES:
        block = [record(FlightEnvironment(count, seed), seed) for seed in range(seeds)]
        all_rows.extend(block)
        ok = [r for r in block if r["status"] == "ok"]
        violations = sum(r["plain_clear"] <= .2 for r in ok)
        print(count, "cylinders:", len(ok), "paths,", violations, "unsafe unprotected curves")
    write_csv(out/"scenes.csv", all_rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--repeats", type=int, default=31)
    args = ap.parse_args()
    benchmark(args.out, args.seeds, args.repeats)

"""Run python main.py to open both figures, or add --save results --no-show."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from flight_environment import FlightEnvironment
from path_planner import TangentPlanner, NoPathError
from trajectory_generator import generate_trajectory
from metrics import length, path_clearance

START, GOAL = (1., 2., 0.), (18., 18., 3.)


def run(count=100, seed=42, save=None, show=True):
    env = FlightEnvironment(count, seed=seed)
    begin = perf_counter()
    planner = TangentPlanner(env, START, GOAL)
    path = planner.plan()
    mid = perf_counter()
    curve = generate_trajectory(path, env)
    end = perf_counter()
    print("Cylinders: %d | seed: %d | active: %d | rounds: %d" %
          (count, seed, len(planner.active), planner.rounds))
    print("Path: %.6f m | waypoints: %d | clearance: %.6f m" %
          (length(path), len(path), path_clearance(path, env)))
    print("Duration: %.6f s | certified clearance >= %.6f m | max interpolation error: %.3g m" %
          (curve.knots[-1], curve.clearance_bound(env),
           np.max(np.linalg.norm(curve.evaluate(curve.knots)-path, axis=1))))
    print("Planning only: %.3f ms (path) + %.3f ms (trajectory)" %
          ((mid-begin)*1e3, (end-mid)*1e3))
    if not show:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plots import time_figure
    t, pos = curve.sample(150)
    fig1 = env.plot_cylinders(path, pos, planner.epsilon, show=False)
    fig2 = time_figure(curve)
    if save is not None:
        out = Path(save)
        out.mkdir(exist_ok=True, parents=True)
        for fig, name in ((fig1, "path"), (fig2, "trajectory")):
            fig.savefig(out/(name+".png"), dpi=200)
            fig.savefig(out/(name+".pdf"))
        for name, data, header in [
                ("waypoints", np.column_stack((curve.knots, path)), "t,x,y,z"),
                ("trajectory", np.column_stack((t, pos)), "t,x,y,z"),
                ("cylinders", env.cylinders, "x,y,h,r")]:
            np.savetxt(out/(name+".csv"), data, fmt="%.12g", delimiter=",",
                       header=header, comments="")
    if show:
        # Both windows are constructed before this single blocking call.
        plt.show()
    else:
        plt.close(fig1)
        plt.close(fig2)
    return path, curve


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save", type=Path)
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    try:
        run(args.count, args.seed, args.save, not args.no_show)
    except (ValueError, NoPathError) as err:
        ap.error(str(err)+" Try another --seed to generate a different scene.")

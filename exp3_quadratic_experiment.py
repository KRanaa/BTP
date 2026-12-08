#!/usr/bin/env python3
"""
Experiment 3 (Quadratic optimization) from "Balanced Stochastic Rounding for
Gradient Averaging".

Setup (from the paper)
----------------------
* Objective: f(theta) = 0.5 * sum_j A_j * theta_j^2, d = 64,
  A_j geometrically spaced from 1 to 100 (optimum is 0).
* Worker gradients: g_t^(w) = A*theta_t + H*a_w + 0.1*z_{t,w}
    - a_w   : fixed per-worker offsets, centered across workers
    - z_t,w : independent standard-normal vectors
* W in {4, 16}, bits b in {2, 4, 8}, H in {0, 0.5}, 20 seeds
* Adam, 400 steps, lr = 0.03, (beta1, beta2) = (0.9, 0.99)
* Six methods: Full, RTN, SR, STRAT, CQ, CRN  ->  1,440 runs
* Shared symmetric per-tensor grid (Eq. 14):
      qmax  = 2^(b-1) - 1
      Delta = max( max_{w,j}|g_{w,j}| / qmax, 1e-12 )
  allowed codes: -qmax, ..., qmax
* Everything is float64, except inside the user's STRAT function (see notes).

STRAT is NOT re-implemented here: it calls `quantize_strat_fractional_protocol`
from your strat_fractional_protocol.py.

Things the paper does not specify (my assumptions, all adjustable by flags):
    * theta_0 ~ N(0, 1)  (--theta0-std)
    * a_w ~ N(0, 1) before centering across workers
    * Adam eps = 1e-8, no weight decay
    * the noise stream z, offsets a_w and theta_0 are shared by all methods
      within a (seed, W, H) trial; rounding randomness is separate per method.

Usage
-----
    python quadratic_experiment.py                      # full 1,440-run experiment
    python quadratic_experiment.py --seeds 3            # quick smoke test
    python quadratic_experiment.py --protocol-file path/to/strat_fractional_protocol.py

Outputs (in --out-dir, default ./quadratic_results):
    runs.csv            one row per run
    summary.csv         per (W, b, H, method): mean +/- 95% t-interval
    paired_vs_sr.csv    per (W, b, H): paired STRAT - SR differences
    trajectories.npz    objective trajectory per run
    fig_quadratic.png   (if matplotlib is installed) trajectories, W=16, b=2, H=0.5
"""

import argparse
import csv
import importlib.util
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

D = 64
METHODS = ["Full", "RTN", "SR", "STRAT", "CQ", "CRN"]
METHOD_OFFSET = {m: 1000 * (i + 1) for i, m in enumerate(METHODS)}

WORKERS = [4, 16]
BITS = [2, 4, 8]
HETERO = [0.0, 0.5]


# ---------------------------------------------------------------------------
# Loading the user's STRAT function
# ---------------------------------------------------------------------------

def load_strat_fractional(path):
    """Import quantize_strat_fractional_protocol from the user's file.

    The user's file imports torchvision at module level (for its MNIST
    experiment). It is not needed here, so if torchvision is missing we
    register empty stand-in modules so the import still succeeds.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path}. Pass --protocol-file with the path to "
            "strat_fractional_protocol.py."
        )
    try:
        import torchvision  # noqa: F401
    except ImportError:
        tv = types.ModuleType("torchvision")
        tv.datasets = types.ModuleType("torchvision.datasets")
        tv.transforms = types.ModuleType("torchvision.transforms")
        sys.modules["torchvision"] = tv
        sys.modules["torchvision.datasets"] = tv.datasets
        sys.modules["torchvision.transforms"] = tv.transforms

    spec = importlib.util.spec_from_file_location("strat_fractional_protocol", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.quantize_strat_fractional_protocol


# ---------------------------------------------------------------------------
# Shared grid and rounding rules  (inputs: G of shape (W, d))
# ---------------------------------------------------------------------------

def make_grid(G, bits):
    qmax = 2 ** (bits - 1) - 1
    delta = max(np.abs(G).max() / qmax, 1e-12)
    z = np.clip(G / delta, -qmax, qmax)
    lower = np.floor(z)
    p = z - lower  # fractional part in [0, 1)
    return qmax, delta, z, lower, p


def quantize_rtn(G, bits, rng, **_):
    _, delta, z, _, _ = make_grid(G, bits)
    return np.rint(z) * delta  # np.rint rounds ties to even


def quantize_sr(G, bits, rng, **_):
    _, delta, _, lower, p = make_grid(G, bits)
    B = rng.random(p.shape) < p  # independent across workers and coordinates
    return (lower + B) * delta


def quantize_crn(G, bits, rng, **_):
    """Common random numbers: B_w = 1{U < p_w} with the SAME U for all workers."""
    _, delta, _, lower, p = make_grid(G, bits)
    U = rng.random(p.shape[1])[None, :]
    B = U < p
    return (lower + B) * delta


def quantize_cq(G, bits, rng, **_):
    """Same-grid correlated-threshold baseline (adapted from Suresh et al.).

    B_i = 1{ (pi_i + V_i) / W < p_i }, pi a random permutation of {0..W-1}
    across workers (drawn independently for each coordinate), V_i ~ U[0,1) iid.
    """
    _, delta, _, lower, p = make_grid(G, bits)
    W, d = p.shape
    pi = np.argsort(rng.random((W, d)), axis=0)  # per-coordinate permutation
    V = rng.random((W, d))
    B = (pi + V) / W < p
    return (lower + B) * delta


def quantize_strat(G, bits, rng, strat_fn=None, torch_gen=None, **_):
    """STRAT via the user's strat_fractional function.

    The user's function expects worker_grads as a list (workers) of lists
    (parameter tensors); here there is a single parameter tensor of size d.
    It recomputes the shared scale itself with the same rule as Eq. (14).
    """
    qmax, delta, _, _, _ = make_grid(G, bits)
    worker_grads = [[torch.from_numpy(G[w].copy())] for w in range(G.shape[0])]
    quantized, _scale, _comm = strat_fn(worker_grads, delta, qmax, torch_gen)
    return np.stack(
        [quantized[w][0].detach().cpu().numpy().astype(np.float64)
         for w in range(G.shape[0])],
        axis=0,
    )


QUANTIZERS = {
    "RTN": quantize_rtn,
    "SR": quantize_sr,
    "STRAT": quantize_strat,
    "CQ": quantize_cq,
    "CRN": quantize_crn,
}


# ---------------------------------------------------------------------------
# One optimization run
# ---------------------------------------------------------------------------

def run_one(method, W, bits, H, seed, args, strat_fn):
    A = np.geomspace(1.0, 100.0, D)
    T = args.steps

    # Data stream: identical for every method (and every bit width) in a trial.
    data_rng = np.random.default_rng([seed, W, int(round(H * 1000))])
    a = data_rng.standard_normal((W, D))
    a -= a.mean(axis=0, keepdims=True)  # centered across workers
    theta = data_rng.standard_normal(D) * args.theta0_std
    noise = data_rng.standard_normal((T, W, D))

    # Rounding randomness: separate stream per method.
    rnd_entropy = [seed, W, bits, int(round(H * 1000)), METHOD_OFFSET[method]]
    rng = np.random.default_rng(rnd_entropy)
    torch_gen = torch.Generator(device="cpu")
    torch_gen.manual_seed(
        int(np.random.SeedSequence(rnd_entropy).generate_state(1, dtype=np.uint32)[0])
    )

    quantizer = QUANTIZERS.get(method)

    m = np.zeros(D)
    v = np.zeros(D)
    b1, b2 = args.beta1, args.beta2
    objective = np.empty(T)
    err_energy = np.zeros(T)

    for t in range(1, T + 1):
        G = A * theta + H * a + 0.1 * noise[t - 1]  # (W, D) worker gradients
        g_true = G.mean(axis=0)

        if method == "Full":
            g = g_true
        else:
            Q = quantizer(G, bits, rng, strat_fn=strat_fn, torch_gen=torch_gen)
            g = Q.mean(axis=0)
            err_energy[t - 1] = np.sum((g - g_true) ** 2)

        # Adam (bias-corrected, no weight decay)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        m_hat = m / (1 - b1 ** t)
        v_hat = v / (1 - b2 ** t)
        theta = theta - args.lr * m_hat / (np.sqrt(v_hat) + args.adam_eps)

        objective[t - 1] = 0.5 * np.sum(A * theta ** 2)

    return {
        "final_objective": float(objective[-1]),
        "mean_error_energy": float(err_energy.mean()),
        "trajectory": objective,
    }


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------

def t_crit(n):
    """Two-sided 95% Student-t critical value for n samples."""
    if n < 2:
        return float("nan")
    try:
        from scipy import stats
        return float(stats.t.ppf(0.975, n - 1))
    except ImportError:
        table = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 8: 2.365,
                 10: 2.262, 20: 2.093, 30: 2.045}
        return table.get(n, 1.96)


def mean_ci(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    mean = float(x.mean())
    if n < 2:
        return mean, float("nan")
    half = t_crit(n) * float(x.std(ddof=1)) / np.sqrt(n)
    return mean, half


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Quadratic optimization experiment")
    ap.add_argument("--protocol-file", default=str(here / "strat_fractional_protocol.py"))
    ap.add_argument("--out-dir", default="./quadratic_results")
    ap.add_argument("--seeds", type=int, default=20, help="number of seeds (0..n-1)")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.99)
    ap.add_argument("--adam-eps", type=float, default=1e-8)
    ap.add_argument("--theta0-std", type=float, default=1.0,
                    help="std of the initial parameters (not specified in the paper)")
    args = ap.parse_args()

    torch.set_num_threads(1)
    strat_fn = load_strat_fractional(args.protocol_file)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    configs = [(W, b, H) for W in WORKERS for b in BITS for H in HETERO]
    seeds = list(range(args.seeds))
    total = len(configs) * len(METHODS) * len(seeds)
    print(f"{len(configs)} settings x {len(METHODS)} methods x {len(seeds)} seeds "
          f"= {total} runs")

    rows = []
    trajectories = {}
    done = 0
    t0 = time.time()

    for (W, b, H) in configs:
        for method in METHODS:
            for seed in seeds:
                res = run_one(method, W, b, H, seed, args, strat_fn)
                rows.append({
                    "W": W, "bits": b, "H": H, "method": method, "seed": seed,
                    "final_objective": res["final_objective"],
                    "mean_error_energy": res["mean_error_energy"],
                })
                trajectories[f"W{W}_b{b}_H{H}_{method}_s{seed}"] = res["trajectory"]
                done += 1
            elapsed = time.time() - t0
            print(f"[{done}/{total}] W={W} b={b} H={H} {method:5s} done "
                  f"({elapsed:.0f}s elapsed)", flush=True)

    # ---- raw runs ----
    with (out_dir / "runs.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(out_dir / "trajectories.npz", **trajectories)

    # ---- group by (W, b, H, method) ----
    def collect(W, b, H, method, key):
        sel = [r for r in rows if r["W"] == W and r["bits"] == b
               and r["H"] == H and r["method"] == method]
        sel.sort(key=lambda r: r["seed"])
        return np.array([r[key] for r in sel])

    with (out_dir / "summary.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["W", "bits", "H", "method",
                    "mean_final_objective", "ci95_final_objective",
                    "mean_error_energy", "ci95_error_energy"])
        for (W, b, H) in configs:
            for method in METHODS:
                fo_m, fo_c = mean_ci(collect(W, b, H, method, "final_objective"))
                ee_m, ee_c = mean_ci(collect(W, b, H, method, "mean_error_energy"))
                w.writerow([W, b, H, method, fo_m, fo_c, ee_m, ee_c])

    # ---- paired STRAT - SR comparison ----
    err_wins = 0
    obj_wins = 0
    paired_rows = []
    for (W, b, H) in configs:
        fo_strat = collect(W, b, H, "STRAT", "final_objective")
        fo_sr = collect(W, b, H, "SR", "final_objective")
        ee_strat = collect(W, b, H, "STRAT", "mean_error_energy")
        ee_sr = collect(W, b, H, "SR", "mean_error_energy")

        d_obj_m, d_obj_c = mean_ci(fo_strat - fo_sr)
        d_err_m, d_err_c = mean_ci(ee_strat - ee_sr)
        err_better = ee_strat.mean() < ee_sr.mean()
        obj_better = fo_strat.mean() < fo_sr.mean()
        err_wins += int(err_better)
        obj_wins += int(obj_better)

        paired_rows.append([
            W, b, H, fo_sr.mean(), fo_strat.mean(), d_obj_m, d_obj_c,
            ee_sr.mean(), ee_strat.mean(), d_err_m, d_err_c,
            int(obj_better), int(err_better),
        ])

    with (out_dir / "paired_vs_sr.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["W", "bits", "H",
                    "SR_final_obj", "STRAT_final_obj",
                    "diff_final_obj(STRAT-SR)", "ci95_diff_final_obj",
                    "SR_err_energy", "STRAT_err_energy",
                    "diff_err_energy(STRAT-SR)", "ci95_diff_err_energy",
                    "strat_lower_obj", "strat_lower_err"])
        w.writerows(paired_rows)

    # ---- console report ----
    print("\n" + "=" * 78)
    print("Mean final objective (lower is better); +/- = 95% t-interval over seeds")
    print("=" * 78)
    header = f"{'W':>3} {'b':>2} {'H':>4} | " + " | ".join(f"{m:>16}" for m in METHODS)
    print(header)
    for (W, b, H) in configs:
        cells = []
        for method in METHODS:
            mean, half = mean_ci(collect(W, b, H, method, "final_objective"))
            cells.append(f"{mean:9.4g}±{half:6.2g}")
        print(f"{W:>3} {b:>2} {H:>4} | " + " | ".join(cells))

    print("\nSTRAT vs SR (paired, per-seed differences)")
    print(f"{'W':>3} {'b':>2} {'H':>4} | {'SR obj':>10} {'STRAT obj':>10} "
          f"{'diff [95% CI]':>28} | {'SR err':>10} {'STRAT err':>10}")
    for r in paired_rows:
        W, b, H, sr_o, st_o, d_o, d_oc, sr_e, st_e, *_ = r
        print(f"{W:>3} {b:>2} {H:>4} | {sr_o:10.4g} {st_o:10.4g} "
              f"{d_o:+11.4g} [{d_o - d_oc:+.3g}, {d_o + d_oc:+.3g}] | "
              f"{sr_e:10.4g} {st_e:10.4g}")

    n_cfg = len(configs)
    print(f"\nSTRAT lowers mean gradient-error energy vs SR in {err_wins}/{n_cfg} settings")
    print(f"STRAT lowers mean final objective vs SR in {obj_wins}/{n_cfg} settings")
    print(f"(paper reports {n_cfg}/{n_cfg} and 8/{n_cfg}; exact numbers depend on "
          "unspecified details such as theta_0)")

    # ---- optional figure (paper Fig. 2a: W=16, b=2, H=0.5) ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        W_f, b_f, H_f = 16, 2, 0.5
        if (W_f, b_f, H_f) in configs:
            fig, ax = plt.subplots(figsize=(5.5, 4))
            for method in METHODS:
                traj = np.stack([trajectories[f"W{W_f}_b{b_f}_H{H_f}_{method}_s{s}"]
                                 for s in seeds])
                ax.plot(np.arange(1, args.steps + 1), traj.mean(axis=0), label=method)
            ax.set_yscale("log")
            ax.set_xlabel("Optimization step")
            ax.set_ylabel("Quadratic objective")
            ax.set_title(f"Quadratic (b={b_f}, H={H_f}, W={W_f})")
            ax.legend()
            fig.tight_layout()
            fig.savefig(out_dir / "fig_quadratic.png", dpi=150)
            print(f"Saved figure: {out_dir / 'fig_quadratic.png'}")
    except ImportError:
        print("matplotlib not installed; skipping figure.")

    print(f"\nResults written to {out_dir.resolve()}")


if __name__ == "__main__":
    main()

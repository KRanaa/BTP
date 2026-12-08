#!/usr/bin/env python3
"""
Experiment 4 (Classification) from "Balanced Stochastic Rounding for Gradient
Averaging".

Setup (from the paper)
----------------------
* Data: scikit-learn bundled WDBC (569 x 30) and digits (1,797 x 64).
  One fixed class-stratified 60/20/20 train/val/test split per dataset;
  standardization fitted on the training part only.
* Models: logistic regression (WDBC), 10-class linear softmax (digits),
  64-32-10 ReLU MLP (digits).
* Workers: equal-size disjoint training partitions, either shuffled (IID) or
  sorted by label (skew). Fewer than W leftover examples are dropped.
  Every worker samples a batch of 32 WITH replacement at every step.
* Ten training seeds, W in {4, 16}, 4-bit messages for all models, plus a
  2-bit / 8-bit sweep for the 16-worker softmax  ->  16 configurations.
* AdamW: betas (0.9, 0.999), eps 1e-8, weight decay 1e-4 on weights only.
  Linear models: 250 steps, lr 0.01.  MLP: 300 steps, lr 0.003.
* Methods: Full (uncompressed reference), RTN, SR, CQ, STRAT, EF-RTN, CRN.
  The 960 "runs" in the paper = 16 configs x 10 seeds x 6 compressed methods;
  the Full reference runs (160 more) come on top of that.
* Grid (Eq. 14), one SHARED symmetric grid PER PARAMETER TENSOR per step:
      qmax = 2^(b-1) - 1,  Delta = max(max_{w,j}|g_{w,j}| / qmax, 1e-12)
* Test data are evaluated only at the fixed final step.
* A "shadow" AdamW consumes the UNQUANTIZED mean gradients along each
  compressed run's current path (it is never applied to the parameters) and
  measures first-moment and update differences.
* All model / gradient / optimizer math is NumPy float64.

STRAT is NOT re-implemented here: it calls `quantize_strat_fractional_protocol`
from your strat_fractional_protocol.py, once per parameter tensor.

Things the paper does not specify (my assumptions):
    * Parameter init: He-normal weights for the MLP, N(0, 0.01^2) weights for
      the linear models, zero biases; identical across methods for a seed.
    * Split seed is fixed (--split-seed, default 0) and shared across all
      training seeds, matching "ten training seeds on one fixed split".
    * Skew partitions: examples are shuffled, then stably sorted by label, then
      cut into W contiguous chunks; leftovers (< W examples) are dropped from
      the end of that ordering.
    * Shadow-update error = mean over steps of ||u_actual - u_shadow||^2 where
      u = m_hat / (sqrt(v_hat) + eps) (the Adam direction, before lr scaling).
      First-moment error = mean over steps of ||m_actual - m_shadow||^2.
      The paper's exact normalization may differ; relative reductions are
      unaffected by a constant factor.
    * Gradient-error energy = mean over steps of ||g_hat_t - g_t||^2 over all
      parameters.

Usage
-----
    python classification_experiment.py                 # full experiment
    python classification_experiment.py --seeds 2       # quick smoke test
    python classification_experiment.py --protocol-file path/to/strat_fractional_protocol.py

Requires: numpy, torch, scikit-learn  (scipy and matplotlib optional).

Outputs (in --out-dir, default ./classification_results):
    runs.csv, summary.csv, paired_vs_sr.csv, val_curves.npz, fig_classification.png
"""

import argparse
import csv
import importlib.util
import sys
import time
import types
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

METHODS = ["Full", "RTN", "SR", "CQ", "STRAT", "EF-RTN", "CRN"]
METHOD_OFFSET = {m: 1000 * (i + 1) for i, m in enumerate(METHODS)}
TASK_ID = {"breast": 0, "digits": 1}
MODEL_ID = {"logreg": 0, "softmax": 1, "mlp": 2}
SPLIT_ID = {"iid": 0, "skew": 1}
TASK_LABEL = {"logreg": "Breast LR", "softmax": "Digits softmax", "mlp": "Digits MLP"}
BATCH = 32


# ---------------------------------------------------------------------------
# Loading the user's STRAT function
# ---------------------------------------------------------------------------

def load_strat_fractional(path):
    """Import quantize_strat_fractional_protocol from the user's file.

    The user's file imports torchvision at module level (for its MNIST run).
    It isn't needed here, so if it's missing we register empty stand-ins.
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
# Data
# ---------------------------------------------------------------------------

def load_task(task, split_seed):
    from sklearn.datasets import load_breast_cancer, load_digits
    from sklearn.model_selection import train_test_split

    if task == "breast":
        X, y = load_breast_cancer(return_X_y=True)
    else:
        X, y = load_digits(return_X_y=True)
    X = X.astype(np.float64)
    y = y.astype(np.int64)

    X_tmp, X_te, y_tmp, y_te = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=split_seed)
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=split_seed)

    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0)
    sd[sd == 0] = 1.0
    return {
        "Xtr": (X_tr - mu) / sd, "ytr": y_tr,
        "Xva": (X_va - mu) / sd, "yva": y_va,
        "Xte": (X_te - mu) / sd, "yte": y_te,
        "F": X.shape[1], "C": int(y.max()) + 1,
    }


def partition(ytr, W, split, rng):
    """Equal-size disjoint worker partitions -> index array of shape (W, n_per)."""
    n = len(ytr)
    per = n // W
    if split == "iid":
        order = rng.permutation(n)
    else:  # skew: shuffle (to randomize ties), then stable sort by label
        perm = rng.permutation(n)
        order = perm[np.argsort(ytr[perm], kind="stable")]
    return order[: per * W].reshape(W, per)


# ---------------------------------------------------------------------------
# Models (manual gradients, batched over workers). Params are lists of arrays;
# worker_grads returns a list of arrays with a leading worker axis (W, *shape).
# ---------------------------------------------------------------------------

def _softmax_ce_grad(logits, y):
    """logits (W,B,C), y (W,B) -> dZ of mean CE per worker, shape (W,B,C)."""
    z = logits - logits.max(axis=-1, keepdims=True)
    P = np.exp(z)
    P /= P.sum(axis=-1, keepdims=True)
    W_, B_, _ = P.shape
    P[np.arange(W_)[:, None], np.arange(B_)[None, :], y] -= 1.0
    return P / B_


def _ce_acc(logits, y):
    z = logits - logits.max(axis=-1, keepdims=True)
    lse = np.log(np.exp(z).sum(axis=-1)) + logits.max(axis=-1)
    ce = float(np.mean(lse - logits[np.arange(len(y)), y]))
    acc = float(np.mean(logits.argmax(axis=-1) == y))
    return ce, acc


class LogReg:
    """Binary logistic regression. params = [w (F,), b (1,)]."""
    is_weight = [True, False]

    def __init__(self, F, C):
        self.F = F

    def init(self, rng):
        return [rng.standard_normal(self.F) * 0.01, np.zeros(1)]

    def worker_grads(self, p, Xb, yb):
        w, b = p
        z = Xb @ w + b[0]                       # (W,B)
        prob = 1.0 / (1.0 + np.exp(-z))
        dz = (prob - yb) / Xb.shape[1]          # (W,B)
        gw = np.einsum("wbf,wb->wf", Xb, dz)
        gb = dz.sum(axis=1, keepdims=True)      # (W,1)
        return [gw, gb]

    def evaluate(self, p, X, y):
        w, b = p
        z = X @ w + b[0]
        ce = float(np.mean(np.logaddexp(0.0, z) - y * z))
        acc = float(np.mean((z > 0) == (y == 1)))
        return ce, acc


class Softmax:
    """Linear softmax classifier. params = [W (F,C), b (C,)]."""
    is_weight = [True, False]

    def __init__(self, F, C):
        self.F, self.C = F, C

    def init(self, rng):
        return [rng.standard_normal((self.F, self.C)) * 0.01, np.zeros(self.C)]

    def worker_grads(self, p, Xb, yb):
        Wm, b = p
        logits = np.matmul(Xb, Wm) + b          # (W,B,C)
        dZ = _softmax_ce_grad(logits, yb)
        return [np.einsum("wbf,wbc->wfc", Xb, dZ), dZ.sum(axis=1)]

    def evaluate(self, p, X, y):
        Wm, b = p
        return _ce_acc(X @ Wm + b, y)


class MLP:
    """64-32-10 ReLU MLP. params = [W1 (F,H), b1 (H,), W2 (H,C), b2 (C,)]."""
    is_weight = [True, False, True, False]

    def __init__(self, F, C, hidden=32):
        self.F, self.C, self.H = F, C, hidden

    def init(self, rng):
        return [
            rng.standard_normal((self.F, self.H)) * np.sqrt(2.0 / self.F),
            np.zeros(self.H),
            rng.standard_normal((self.H, self.C)) * np.sqrt(2.0 / self.H),
            np.zeros(self.C),
        ]

    def worker_grads(self, p, Xb, yb):
        W1, b1, W2, b2 = p
        pre = np.matmul(Xb, W1) + b1            # (W,B,H)
        h = np.maximum(pre, 0.0)
        logits = np.matmul(h, W2) + b2          # (W,B,C)
        dZ = _softmax_ce_grad(logits, yb)
        gW2 = np.einsum("wbh,wbc->whc", h, dZ)
        gb2 = dZ.sum(axis=1)
        dpre = np.matmul(dZ, W2.T) * (pre > 0)
        gW1 = np.einsum("wbf,wbh->wfh", Xb, dpre)
        gb1 = dpre.sum(axis=1)
        return [gW1, gb1, gW2, gb2]

    def evaluate(self, p, X, y):
        W1, b1, W2, b2 = p
        h = np.maximum(X @ W1 + b1, 0.0)
        return _ce_acc(h @ W2 + b2, y)


MODELS = {"logreg": LogReg, "softmax": Softmax, "mlp": MLP}


# ---------------------------------------------------------------------------
# Shared grid and rounding rules (G has shape (W, n): one parameter tensor)
# ---------------------------------------------------------------------------

def make_grid(G, bits):
    qmax = 2 ** (bits - 1) - 1
    delta = max(np.abs(G).max() / qmax, 1e-12)
    z = np.clip(G / delta, -qmax, qmax)
    lower = np.floor(z)
    return qmax, delta, z, lower, z - lower


def quantize_rtn(G, bits, rng, **_):
    _, delta, z, _, _ = make_grid(G, bits)
    return np.rint(z) * delta  # ties to even


def quantize_sr(G, bits, rng, **_):
    _, delta, _, lower, p = make_grid(G, bits)
    return (lower + (rng.random(p.shape) < p)) * delta


def quantize_crn(G, bits, rng, **_):
    _, delta, _, lower, p = make_grid(G, bits)
    U = rng.random(p.shape[1])[None, :]  # same U for all workers
    return (lower + (U < p)) * delta


def quantize_cq(G, bits, rng, **_):
    """Same-grid correlated-threshold baseline (adapted from Suresh et al.)."""
    _, delta, _, lower, p = make_grid(G, bits)
    W, n = p.shape
    pi = np.argsort(rng.random((W, n)), axis=0)  # per-coordinate permutation
    V = rng.random((W, n))
    return (lower + ((pi + V) / W < p)) * delta


def quantize_strat(G, bits, rng, strat_fn=None, tgen=None, **_):
    """STRAT via the user's strat_fractional function (single tensor per call)."""
    qmax, delta, _, _, _ = make_grid(G, bits)
    worker_grads = [[torch.from_numpy(np.ascontiguousarray(G[w]))]
                    for w in range(G.shape[0])]
    quantized, _scale, _comm = strat_fn(worker_grads, delta, qmax, tgen)
    return np.stack([quantized[w][0].detach().cpu().numpy().astype(np.float64)
                     for w in range(G.shape[0])], axis=0)


QUANTIZERS = {
    "RTN": quantize_rtn, "SR": quantize_sr, "CQ": quantize_cq,
    "STRAT": quantize_strat, "CRN": quantize_crn,
}


# ---------------------------------------------------------------------------
# One training run
# ---------------------------------------------------------------------------

def train_run(method, model, data, trial, cfg, args, strat_fn):
    W, bits, T, lr = cfg["W"], cfg["bits"], cfg["steps"], cfg["lr"]
    b1, b2, eps, wd = 0.9, 0.999, 1e-8, args.weight_decay

    params = [p.copy() for p in trial["init"]]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    ms = [np.zeros_like(p) for p in params]   # shadow moments
    vs = [np.zeros_like(p) for p in params]
    resid = [np.zeros((W,) + p.shape) for p in params] if method == "EF-RTN" else None

    entropy = [trial["seed"], cfg["cfg_id"], METHOD_OFFSET[method]]
    rng = np.random.default_rng(entropy)
    tgen = torch.Generator(device="cpu")
    tgen.manual_seed(int(np.random.SeedSequence(entropy).generate_state(1, dtype=np.uint32)[0]))

    compressed = method != "Full"
    err_energy = upd_err = mom_err = 0.0
    val_curve = np.empty(T)

    for t in range(1, T + 1):
        idx = trial["gidx"][t - 1]                       # (W, BATCH)
        Xb, yb = data["Xtr"][idx], data["ytr"][idx]
        grads = model.worker_grads(params, Xb, yb)       # list of (W, *shape)
        g_true = [G.mean(axis=0) for G in grads]

        if not compressed:
            g_hat = g_true
        else:
            g_hat = []
            for i, G in enumerate(grads):
                Gf = G.reshape(W, -1)
                if method == "EF-RTN":
                    Zf = Gf + resid[i].reshape(W, -1)    # error-feedback input
                    Q = quantize_rtn(Zf, bits, rng)      # grid fitted to z_t
                    resid[i] = (Zf - Q).reshape(G.shape)
                else:
                    Q = QUANTIZERS[method](Gf, bits, rng, strat_fn=strat_fn, tgen=tgen)
                g_hat.append(Q.mean(axis=0).reshape(G.shape[1:]))
            err_energy += sum(float(np.sum((gh - gt) ** 2))
                              for gh, gt in zip(g_hat, g_true))

        bc1, bc2 = 1.0 - b1 ** t, 1.0 - b2 ** t
        for i in range(len(params)):
            m[i] = b1 * m[i] + (1 - b1) * g_hat[i]
            v[i] = b2 * v[i] + (1 - b2) * g_hat[i] ** 2
            u_act = (m[i] / bc1) / (np.sqrt(v[i] / bc2) + eps)

            if compressed:  # shadow optimizer on unquantized gradients (not applied)
                ms[i] = b1 * ms[i] + (1 - b1) * g_true[i]
                vs[i] = b2 * vs[i] + (1 - b2) * g_true[i] ** 2
                u_sh = (ms[i] / bc1) / (np.sqrt(vs[i] / bc2) + eps)
                upd_err += float(np.sum((u_act - u_sh) ** 2))
                mom_err += float(np.sum((m[i] - ms[i]) ** 2))

            if wd > 0 and model.is_weight[i]:            # decoupled weight decay
                params[i] *= (1.0 - lr * wd)
            params[i] -= lr * u_act

        val_curve[t - 1] = model.evaluate(params, data["Xva"], data["yva"])[0]

    test_ce, test_acc = model.evaluate(params, data["Xte"], data["yte"])  # final step only
    return {
        "test_ce": test_ce, "test_acc": test_acc, "val_ce": float(val_curve[-1]),
        "err_energy": err_energy / T,
        "shadow_update_err": upd_err / T, "shadow_moment_err": mom_err / T,
        "val_curve": val_curve,
    }


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------

def t_crit(n):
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
    if n < 2:
        return float(x.mean()), float("nan")
    return float(x.mean()), t_crit(n) * float(x.std(ddof=1)) / np.sqrt(n)


def cfg_label(c):
    s = f"{TASK_LABEL[c['model']]} ({c['W']}, {'IID' if c['split'] == 'iid' else 'skew'})"
    return s + ("" if c["bits"] == 4 else f" {c['bits']}-bit")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_configs():
    cfgs = []
    for task, model in [("breast", "logreg"), ("digits", "softmax"), ("digits", "mlp")]:
        for W in (4, 16):
            for split in ("iid", "skew"):
                cfgs.append({"task": task, "model": model, "W": W, "split": split, "bits": 4})
    for bits in (2, 8):  # precision sweep: 16-worker softmax
        for split in ("iid", "skew"):
            cfgs.append({"task": "digits", "model": "softmax", "W": 16, "split": split, "bits": bits})
    for i, c in enumerate(cfgs):
        c["cfg_id"] = i
        c["steps"] = 300 if c["model"] == "mlp" else 250
        c["lr"] = 0.003 if c["model"] == "mlp" else 0.01
    return cfgs


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Classification experiment")
    ap.add_argument("--protocol-file", default=str(here / "strat_fractional_protocol.py"))
    ap.add_argument("--out-dir", default="./classification_results")
    ap.add_argument("--seeds", type=int, default=10, help="number of training seeds (0..n-1)")
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    args = ap.parse_args()

    torch.set_num_threads(1)
    strat_fn = load_strat_fractional(args.protocol_file)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    configs = build_configs()
    tasks = {t: load_task(t, args.split_seed) for t in ("breast", "digits")}
    seeds = list(range(args.seeds))
    total = len(configs) * len(seeds) * len(args.methods)
    print(f"{len(configs)} configs x {len(seeds)} seeds x {len(args.methods)} methods = {total} runs")

    rows, curves = [], {}
    done, t0 = 0, time.time()

    for cfg in configs:
        data = tasks[cfg["task"]]
        model = MODELS[cfg["model"]](data["F"], data["C"])
        W = cfg["W"]
        for seed in seeds:
            # Trial-level randomness: identical for every method.
            trial_rng = np.random.default_rng(
                [seed, TASK_ID[cfg["task"]], MODEL_ID[cfg["model"]], W, SPLIT_ID[cfg["split"]]])
            parts = partition(data["ytr"], W, cfg["split"], trial_rng)      # (W, n_per)
            local = trial_rng.integers(0, parts.shape[1], size=(cfg["steps"], W, BATCH))
            gidx = parts[np.arange(W)[None, :, None], local]                # (T, W, BATCH)
            init = model.init(trial_rng)
            trial = {"seed": seed, "gidx": gidx, "init": init}

            for method in args.methods:
                res = train_run(method, model, data, trial, cfg, args, strat_fn)
                curve = res.pop("val_curve")
                key = f"{cfg_label(cfg)}|{method}|s{seed}"
                curves[key] = curve
                rows.append({"cfg": cfg_label(cfg), "model": cfg["model"], "W": W,
                             "split": cfg["split"], "bits": cfg["bits"],
                             "method": method, "seed": seed, **res})
                done += 1
            print(f"[{done}/{total}] {cfg_label(cfg)} seed={seed} "
                  f"({time.time() - t0:.0f}s elapsed)", flush=True)

    # ---- raw outputs ----
    with (out_dir / "runs.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(out_dir / "val_curves.npz", **curves)

    # ---- group ----
    g = defaultdict(list)
    for r in rows:
        g[(r["cfg"], r["method"])].append(r)

    def arr(cfg, method, key):
        return np.array([r[key] for r in sorted(g[(cfg, method)], key=lambda r: r["seed"])])

    labels = [cfg_label(c) for c in configs]
    methods = args.methods

    with (out_dir / "summary.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cfg", "method", "test_ce", "test_ce_ci95", "test_acc", "test_acc_ci95",
                    "err_energy", "shadow_update_err", "shadow_moment_err"])
        for lab in labels:
            for meth in methods:
                ce_m, ce_c = mean_ci(arr(lab, meth, "test_ce"))
                ac_m, ac_c = mean_ci(arr(lab, meth, "test_acc"))
                w.writerow([lab, meth, ce_m, ce_c, ac_m, ac_c,
                            arr(lab, meth, "err_energy").mean(),
                            arr(lab, meth, "shadow_update_err").mean(),
                            arr(lab, meth, "shadow_moment_err").mean()])

    # ---- Table II (four-bit) ----
    print("\n" + "=" * 100)
    print("Table II analogue: mean test cross entropy ± 95% t-interval (four-bit settings)")
    print("=" * 100)
    print(f"{'Task (W, split)':<28}" + "".join(f"{m:>16}" for m in methods))
    for c in configs:
        if c["bits"] != 4:
            continue
        lab = cfg_label(c)
        cells = []
        for meth in methods:
            mean, half = mean_ci(arr(lab, meth, "test_ce"))
            cells.append(f"{mean:.4f}±{half:.4f}")
        print(f"{lab:<28}" + "".join(f"{x:>16}" for x in cells))

    # ---- headline comparison STRAT vs SR ----
    if "STRAT" in methods and "SR" in methods:
        paired_rows = []
        ce_lower = acc_hi = acc_tie = acc_lo = fav_strat = fav_sr = 0
        err_red, upd_red = [], []
        for lab in labels:
            d_ce = arr(lab, "STRAT", "test_ce") - arr(lab, "SR", "test_ce")
            d_m, d_c = mean_ci(d_ce)
            a_st, a_sr = arr(lab, "STRAT", "test_acc").mean(), arr(lab, "SR", "test_acc").mean()
            ce_lower += int(d_ce.mean() < 0)
            if abs(a_st - a_sr) < 1e-12:
                acc_tie += 1
            elif a_st > a_sr:
                acc_hi += 1
            else:
                acc_lo += 1
            lo, hi = d_m - d_c, d_m + d_c
            fav_strat += int(hi < 0)
            fav_sr += int(lo > 0)
            e_sr, e_st = arr(lab, "SR", "err_energy").mean(), arr(lab, "STRAT", "err_energy").mean()
            u_sr, u_st = arr(lab, "SR", "shadow_update_err").mean(), arr(lab, "STRAT", "shadow_update_err").mean()
            err_red.append(100 * (1 - e_st / e_sr))
            upd_red.append(100 * (1 - u_st / u_sr))
            paired_rows.append([lab, d_m, d_c, int((d_ce < 0).sum()), len(d_ce),
                                err_red[-1], upd_red[-1]])

        with (out_dir / "paired_vs_sr.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["cfg", "test_ce_diff(STRAT-SR)", "ci95", "wins", "n",
                        "err_energy_reduction_%", "shadow_update_reduction_%"])
            w.writerows(paired_rows)

        n = len(labels)
        print("\n" + "=" * 100)
        print("Table III analogue: paired MLP test-loss differences, STRAT - SR (four-bit)")
        print("=" * 100)
        for r in paired_rows:
            if "MLP" in r[0]:
                print(f"{r[0]:<28} {r[1]:+.4f} [{r[1] - r[2]:+.4f}, {r[1] + r[2]:+.4f}]  wins {r[3]}/{r[4]}")

        print("\n" + "=" * 100)
        print(f"Headline numbers over {n} configurations (paper values in parentheses)")
        print("=" * 100)
        print(f"Gradient-error energy reduction vs SR: {min(err_red):.2f}% – {max(err_red):.2f}%   (68.83–93.95%)")
        print(f"Shadow-update error reduction vs SR:   {min(upd_red):.2f}% – {max(upd_red):.2f}%   (45.5–90.6%)")
        print(f"Mean test CE lower for STRAT:          {ce_lower}/{n}   (15/16)")
        print(f"Mean accuracy higher / tied / lower:   {acc_hi} / {acc_tie} / {acc_lo}   (7 / 6 / 3)")
        print(f"Paired 95% CI favors STRAT / SR:       {fav_strat} / {fav_sr}   (9 / 0)")
        print("(Exact numbers depend on unspecified details such as initialization.)")

    # ---- optional figure (paper Fig. 2b and 2c) ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        lab_b = "Digits MLP (16, skew)"
        for meth in methods:
            cv = np.stack([curves[f"{lab_b}|{meth}|s{s}"] for s in seeds])
            axes[0].plot(np.arange(1, cv.shape[1] + 1), cv.mean(axis=0), label=meth)
        axes[0].set_yscale("log")
        axes[0].set_xlabel("Optimization step")
        axes[0].set_ylabel("Validation cross entropy")
        axes[0].set_title("Digits MLP (4-bit, 16 skew workers)")
        axes[0].legend(fontsize=7)

        bits_list = [2, 4, 8]
        for meth in methods:
            ys = []
            for b in bits_list:
                lab = f"Digits softmax (16, skew)" + ("" if b == 4 else f" {b}-bit")
                ys.append(arr(lab, meth, "test_ce").mean())
            axes[1].plot(bits_list, ys, marker="o", label=meth)
        axes[1].set_xscale("log", base=2)
        axes[1].set_xticks(bits_list)
        axes[1].set_xticklabels([str(b) for b in bits_list])
        axes[1].set_xlabel("Message bits, b")
        axes[1].set_ylabel("Test cross entropy")
        axes[1].set_title("Digits softmax (16 skew workers)")
        fig.tight_layout()
        fig.savefig(out_dir / "fig_classification.png", dpi=150)
        print(f"Saved figure: {out_dir / 'fig_classification.png'}")
    except (ImportError, KeyError) as exc:
        print(f"Skipping figure ({type(exc).__name__}: {exc}).")

    print(f"\nResults written to {out_dir.resolve()}")


if __name__ == "__main__":
    main()

"""CSCI 567 HW4, Problem 2: gradient boosting with stumps, for the logistic loss.

Fill in every function marked TODO. Allowed packages: numpy, matplotlib only.
Run from this directory:  python gboost.py
Do not change the seed, split, shrinkage values, or round counts -- your numbers must
be comparable to ours.

Data: data/wdbc.csv, the HW2 dataset (Breast Cancer Wisconsin, Diagnostic; UCI ML
Repository), with HW2's exact shuffle and 60/20/20 split.
Labels here are y in {-1,+1} (+1 = malignant), as in the lecture's boosting slides.
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = "data/wdbc.csv"
ROUNDS = 400
NUS = [1.0, 0.1]

FEATURE_NAMES = [f"{s} {n}" for s in ("mean", "SE", "worst") for n in (
    "radius", "texture", "perimeter", "area", "smoothness", "compactness",
    "concavity", "concave points", "symmetry", "fractal dimension")]


def load_and_split(path):
    """HW2's split: shuffle with seed 567, 60/20/20. Labels mapped to {-1,+1}."""
    raw = np.loadtxt(path, delimiter=",")
    rng = np.random.default_rng(567)
    raw = raw[rng.permutation(len(raw))]
    y, X = 2 * raw[:, 0] - 1, raw[:, 1:]
    n = len(y)
    n_tr, n_va = int(0.6 * n), int(0.2 * n)
    return (X[:n_tr], y[:n_tr], X[n_tr:n_tr + n_va], y[n_tr:n_tr + n_va],
            X[n_tr + n_va:], y[n_tr + n_va:])


def make_rings(n, rng):
    """PROVIDED (Problem 2.4). Problem 1's rings, with labels -1 (radius 1) and +1 (radius 2)."""
    y = np.where(rng.random(n) < 0.5, 1.0, -1.0)
    rad = np.where(y > 0, 2.0, 1.0) + 0.3 * rng.normal(size=n)
    th = rng.uniform(0, 2 * np.pi, n)
    return np.c_[rad * np.cos(th), rad * np.sin(th)], y


def make_xor(n, rng):
    """PROVIDED (Problem 2.4). Problem 1's xor, with labels -1 and +1 (+1 iff x_1 x_2 > 0)."""
    X = rng.uniform(-1, 1, (n, 2))
    return X, np.where(X[:, 0] * X[:, 1] > 0, 1.0, -1.0)


def logistic_loss(f, y):
    """PROVIDED. Mean of log(1 + exp(-y f)), computed stably."""
    a = -y * f
    return float(np.mean(np.maximum(a, 0) + np.log1p(np.exp(-np.abs(a)))))


def error_rate(f, y):
    """PROVIDED. Fraction of points with sign(f) != y (f = 0 counts as +1)."""
    return float(np.mean(np.where(f >= 0, 1.0, -1.0) != y))


# ============================================================
# The weak learner (provided)
# ============================================================

def fit_stump(X, r):
    """PROVIDED. Least-squares regression stump. Among all features j and thresholds t, find the
    stump  h(x) = c_left if x[j] <= t else c_right  minimizing sum_i (r_i - h(x_i))^2,
    where c_left / c_right are the means of r on the two sides.

    Candidate thresholds for feature j: midpoints between consecutive DISTINCT sorted
    values of X[:, j] (never split between two equal values). Ties in the squared error:
    keep the first one found, scanning features in order j = 0, 1, ... and, within a
    feature, thresholds in increasing order (np.argmin does this).

    One sort per feature, then cumulative sums: minimizing the squared error is the same
    as maximizing  S_left^2 / n_left + S_right^2 / n_right,  where S is the sum of r on
    each side, so all thresholds of a feature are scored at once.

    Return (j, t, c_left, c_right)."""
    n, d = X.shape
    k = np.arange(1, n)
    total = r.sum()
    best = (-np.inf, None)
    for j in range(d):
        order = np.argsort(X[:, j], kind="stable")
        xs, rs = X[order, j], r[order]
        s_left = np.cumsum(rs)[:-1]
        gain = s_left ** 2 / k + (total - s_left) ** 2 / (n - k)
        ok = xs[1:] > xs[:-1]
        if not ok.any():
            continue
        gain = np.where(ok, gain, -np.inf)
        i = int(np.argmax(gain))
        if gain[i] > best[0]:
            best = (gain[i], (j, 0.5 * (xs[i] + xs[i + 1]),
                              s_left[i] / (i + 1), (total - s_left[i]) / (n - i - 1)))
    return best[1]


def stump_predict(stump, X):
    """PROVIDED. Predictions of a stump (j, t, c_left, c_right) on the rows of X."""
    j, t, cl, cr = stump
    return np.where(X[:, j] <= t, cl, cr)


# ============================================================
# Problem 2.2: gradient boosting
# ============================================================

def neg_gradient(f, y):
    """r_i = - d/df log(1 + exp(-y_i f)) at f = f_i (your formula from 2.1): the residual
    between the 0/1 label and the predicted probability sigma(f_i).
    Must not overflow for large |f|."""
    z = y * f
    pos_mask = z >= 0
    z_pos = np.where(pos_mask, z, 0.0)
    z_neg = np.where(~pos_mask, z, 0.0)
    prob_pos_err = np.where(
        pos_mask,
        np.exp(-z_pos) / (1.0 + np.exp(-z_pos)),
        1.0 / (1.0 + np.exp(-z_neg)),
    )
    return y * prob_pos_err


def boost(X, y, rounds, nu):
    """Gradient boosting for the logistic loss with stumps (Lecture 08).

    f_0 is the constant minimizing the training loss: f_0 = log(n_plus / n_minus).
    For b = 1..rounds, with f = f_{b-1} on the training set:
      1. r = neg_gradient(f, y), the residuals of the current model;
      2. h_b = fit_stump(X, r): a stump fit to the residuals by least squares;
      3. f_b = f_{b-1} + nu * h_b   (use stump_predict).
    Return (f0, stumps): the constant and the list of the stumps h_b."""
    n_plus = np.sum(y > 0)
    n_minus = np.sum(y < 0)
    f0 = float(np.log(n_plus / n_minus))

    f = np.full(len(y), f0, dtype=float)
    stumps = []
    for _ in range(rounds):
        r = neg_gradient(f, y)
        stump = fit_stump(X, r)
        stumps.append(stump)
        f = f + nu * stump_predict(stump, X)

    return f0, stumps


def staged_scores(f0, stumps, nu, X):
    """PROVIDED. Scores after every round: array F of shape (rounds + 1, len(X)) with F[b] = f_b(X)
    (row 0 is the constant f_0)."""
    F = np.empty((len(stumps) + 1, len(X)))
    F[0] = f0
    for b, h in enumerate(stumps):
        F[b + 1] = F[b] + nu * stump_predict(h, X)
    return F


if __name__ == "__main__":
    Xtr, ytr, Xva, yva, Xte, yte = load_and_split(DATA)

    # ---- the provided stump on a tiny example and on the labels ----
    print("== provided stump: sanity check ==")
    Xtoy = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 1.0], [4.0, 1.0], [4.0, 2.0]])
    rtoy = np.array([1.0, 1.0, -1.0, 3.0, 3.0])
    j, t, cl, cr = fit_stump(Xtoy, rtoy)
    print(f"toy stump: feature {j}, t = {t:.2f}, c_left = {cl:.4f}, c_right = {cr:.4f}")
    j, t, cl, cr = fit_stump(Xtr, ytr)
    print(f"first stump on the labels: feature {j} ({FEATURE_NAMES[j]}), t = {t:.4f}, "
          f"c_left = {cl:+.4f}, c_right = {cr:+.4f}")
    print(f"   its training error = {error_rate(stump_predict((j, t, cl, cr), Xtr), ytr):.4f}")

    # ---- 2.2 / 2.3: boosting ----
    runs = {}
    for nu in NUS:
        f0, stumps = boost(Xtr, ytr, ROUNDS, nu)
        Ftr, Fva = staged_scores(f0, stumps, nu, Xtr), staged_scores(f0, stumps, nu, Xva)
        tr_loss = [logistic_loss(f, ytr) for f in Ftr]
        va_loss = [logistic_loss(f, yva) for f in Fva]
        tr_err = [error_rate(f, ytr) for f in Ftr]
        va_err = [error_rate(f, yva) for f in Fva]
        runs[nu] = (f0, stumps, tr_loss, va_loss, tr_err, va_err)
        print(f"== 2.2 / 2.3: nu = {nu} ==")
        print(f"{'round':>6} {'train loss':>11} {'val loss':>9} {'train err':>10} {'val err':>8}")
        for b in (0, 1, 10, 50, 100, 200, 400):
            print(f"{b:6d} {tr_loss[b]:11.4f} {va_loss[b]:9.4f} {tr_err[b]:10.4f} {va_err[b]:8.4f}")
        b_star = int(np.argmin(va_loss))
        Fte = staged_scores(f0, stumps[:b_star], nu, Xte)
        print(f"best round by validation LOSS: b* = {b_star}, val loss = {va_loss[b_star]:.4f}, "
              f"val err = {va_err[b_star]:.4f}")
        print(f"test error at b* = {error_rate(Fte[-1], yte):.4f}")
        used = sorted(set(h[0] for h in stumps[:b_star]))
        print(f"distinct features used in the first b* rounds: {len(used)} of 30")
        counts = np.bincount([h[0] for h in stumps[:b_star]], minlength=30)
        top = np.argsort(-counts, kind="stable")[:5]
        print("   most used: " + ", ".join(f"{FEATURE_NAMES[j]} ({counts[j]})" for j in top))

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for nu, c in zip(NUS, ("C3", "C0")):
        _, _, tr_loss, va_loss, tr_err, va_err = runs[nu]
        ax[0].plot(tr_loss, c + "--", label=f"train, nu = {nu}")
        ax[0].plot(va_loss, c, label=f"validation, nu = {nu}")
        ax[1].plot(tr_err, c + "--", label=f"train, nu = {nu}")
        ax[1].plot(va_err, c, label=f"validation, nu = {nu}")
    ax[0].set_yscale("log"); ax[0].set_xlabel("round $b$"); ax[0].set_ylabel("logistic loss (log scale)")
    ax[1].set_xlabel("round $b$"); ax[1].set_ylabel("error rate"); ax[1].set_ylim(0, 0.12); ax[0].set_ylim(1e-3, 2)
    ax[0].legend(fontsize=8); ax[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("boosting_curves.pdf")
    plt.close()

    # ---- 2.4: two synthetic 2-D datasets ----
    print("== 2.4 ==")
    rng = np.random.default_rng(4)
    for name, gen in (("rings", make_rings), ("xor", make_xor)):
        Xs, ys = gen(400, rng)
        Xv, yv = gen(1000, rng)
        f0, stumps = boost(Xs, ys, 200, 0.1)
        Fs, Fv = staged_scores(f0, stumps, 0.1, Xs), staged_scores(f0, stumps, 0.1, Xv)
        print(f"{name:>5}: " + "  ".join(
            f"b={b}: train {error_rate(Fs[b], ys):.3f} / val {error_rate(Fv[b], yv):.3f}"
            for b in (1, 10, 50, 200)))

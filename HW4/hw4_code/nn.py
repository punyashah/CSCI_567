"""CSCI 567 HW4, Problem 1: a neural network from scratch.

Fill in every function marked TODO. Allowed packages: numpy, matplotlib only.
Run from this directory:  python nn.py   (takes about a minute)
Do not change the seeds, sizes, step sizes, or the reporting code at the bottom.

Conventions (Lecture 07, in batch form). A batch is a matrix X0 with one example per ROW.
Layer l = 1..L+1 has weights W[l-1] of shape (d_{l-1}, d_l) and bias b[l-1] of shape (d_l,):
    Z_l = X_{l-1} W_l + b_l,      X_l = g(Z_l) for l <= L,      output logit = Z_{L+1}.
Labels y are in {0,1}; the loss is the mean logistic loss of the logits.
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ACTS = {  # name -> (g, g')
    "identity": (lambda z: z, lambda z: np.ones_like(z)),
    "relu": (lambda z: np.maximum(z, 0), lambda z: (z > 0).astype(float)),
    "tanh": (np.tanh, lambda z: 1 - np.tanh(z) ** 2),
    "sigmoid": (lambda z: 1 / (1 + np.exp(-z)), lambda z: np.exp(-z) / (1 + np.exp(-z)) ** 2),
}


def make_rings(n, rng):
    """PROVIDED. HW2's concentric rings: label 0 near radius 1, label 1 near radius 2."""
    y = (rng.random(n) < 0.5).astype(float)
    rad = 1.0 + y + 0.3 * rng.normal(size=n)
    th = rng.uniform(0, 2 * np.pi, n)
    return np.c_[rad * np.cos(th), rad * np.sin(th)], y


def make_xor(n, rng):
    """PROVIDED. Uniform on [-1,1]^2, label 1 iff x_1 x_2 > 0."""
    X = rng.uniform(-1, 1, (n, 2))
    return X, (X[:, 0] * X[:, 1] > 0).astype(float)


def init_params(sizes, rng):
    """PROVIDED. He initialization (Discussion 07): W_l ~ N(0, 2 / d_{l-1}), b_l = 0.
    Returns the list [W_1, b_1, ..., W_{L+1}, b_{L+1}]."""
    params = []
    for d_in, d_out in zip(sizes[:-1], sizes[1:]):
        params += [rng.normal(size=(d_in, d_out)) * np.sqrt(2.0 / d_in), np.zeros(d_out)]
    return params


def logistic_loss(logits, y):
    """PROVIDED. Mean logistic loss, labels in {0,1}, computed stably."""
    a = np.where(y == 1, -logits, logits)
    return float(np.mean(np.maximum(a, 0) + np.log1p(np.exp(-np.abs(a)))))


def error_rate(logits, y):
    """PROVIDED."""
    return float(np.mean((logits >= 0) != (y == 1)))


# ============================================================
# Problem 1.1: forward pass and backpropagation
# ============================================================

def forward(params, X0, act):
    """PROVIDED. Forward pass. Return (logits, Xs, Zs):
      logits : shape (n,), the output Z_{L+1} flattened;
      Xs     : the list [X_0, X_1, ..., X_L] of layer inputs (X_0 is the batch);
      Zs     : the list [Z_1, ..., Z_{L+1}] of pre-activations.
    `act` is a key of ACTS; g = ACTS[act][0]."""
    g = ACTS[act][0]
    Xs, Zs = [X0], []
    n_layers = len(params) // 2
    for l in range(n_layers):
        Z = Xs[-1] @ params[2 * l] + params[2 * l + 1]
        Zs.append(Z)
        if l < n_layers - 1:
            Xs.append(g(Z))
    return Zs[-1][:, 0], Xs, Zs


def backward(params, Xs, Zs, y, act):
    """Backpropagation for the MEAN logistic loss over the batch. Return the list of
    gradients [dW_1, db_1, ..., dW_{L+1}, db_{L+1}], same shapes as params.

    Output error signal (your derivation in 1.1(a)):  Delta_{L+1} = (sigma(Z_{L+1}) - y) / n,
    as an (n, 1) matrix. Then for l = L..1:  Delta_l = (Delta_{l+1} W_{l+1}^T) * g'(Z_l),
    and for every l:  dW_l = X_{l-1}^T Delta_l,  db_l = column sums of Delta_l.
    Compute sigma(Z_{L+1}) without overflow."""
    # TODO: implement
    g_prime = ACTS[act][1]
    n = y.shape[0]
    n_layers = len(params) // 2
    z = Zs[-1]

    sigmoid = np.where(
        z >= 0,
        1.0 / (1.0 + np.exp(-z)),
        np.exp(z) / (1.0 + np.exp(z)),
    )

    delta = (sigmoid - y.reshape(n, 1)) / n
    grads = [None] * len(params)

    for l in range(n_layers, 0, -1):
        grads[2 * (l - 1)] = Xs[l - 1].T @ delta
        grads[2 * (l - 1) + 1] = np.sum(delta, axis=0)
        if l > 1:
            W = params[2 * (l - 1)]
            delta = (delta @ W.T) * g_prime(Zs[l - 2])
    
    return grads


def grad_check(sizes, act, rng, eps=1e-6):
    """PROVIDED. Largest relative error between backward() and central differences."""
    params = init_params(sizes, rng)
    for p in params[1::2]:
        p += 0.1 * rng.normal(size=p.shape)
    X = rng.normal(size=(7, sizes[0]))
    y = (rng.random(7) < 0.5).astype(float)
    _, Xs, Zs = forward(params, X, act)
    grads = backward(params, Xs, Zs, y, act)
    worst = 0.0
    for p, g in zip(params, grads):
        num = np.zeros_like(p)
        it = np.nditer(p, flags=["multi_index"])
        for _ in it:
            i = it.multi_index
            old = p[i]
            p[i] = old + eps; lp = logistic_loss(forward(params, X, act)[0], y)
            p[i] = old - eps; lm = logistic_loss(forward(params, X, act)[0], y)
            p[i] = old
            num[i] = (lp - lm) / (2 * eps)
        worst = max(worst, np.abs(num - g).max() / (np.abs(num).max() + np.abs(g).max() + 1e-12))
    return worst


# ============================================================
# Problem 1.2: optimizers
# ============================================================

def sgd_step(params, grads, state, eta):
    """PROVIDED. Plain SGD: w <- w - eta g for every array in params (update IN PLACE with -=).
    `state` is unused. Returns state."""
    for p, g in zip(params, grads):
        p -= eta * g
    return state


def momentum_step(params, grads, state, eta, rho=0.9):
    """PROVIDED. SGD with momentum (Lecture 07): v <- rho v + g,  w <- w - eta v, in place.
    `state` is None on the first call; return the new state (the list of velocities)."""
    if state is None:
        state = [np.zeros_like(p) for p in params]
    for p, g, v in zip(params, grads, state):
        v *= rho
        v += g
        p -= eta * v
    return state


def adam_step(params, grads, state, eta, beta1=0.9, beta2=0.999, eps=1e-8):
    """Adam (Lecture 07), with bias correction, in place.
    `state` is None on the first call; return the new state (t, list of m, list of v)."""
    # TODO: implement
    if state is None:
        ms = [np.zeros_like(p) for p in params]
        vs = [np.zeros_like(p) for p in params]
        state = (0, ms, vs)
    
    t, ms, vs = state
    t += 1

    for p, g, m, v in zip(params, grads, ms, vs):
        m *= beta1
        m += (1 - beta1) * g
        v *= beta2
        v += (1 - beta2) * (g * g)
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        p -= eta * m_hat / (np.sqrt(v_hat) + eps)
    
    return (t, ms, vs)


def train(sizes, act, X, y, step, eta, epochs, seed=0, batch=32, loss_scale=1.0):
    """PROVIDED. Minibatch training. `loss_scale` multiplies the loss (hence every
    gradient) by a constant. Returns (params, list of the full-batch training loss after
    each epoch, unscaled)."""
    rng = np.random.default_rng(seed)
    params = init_params(sizes, rng)
    state, hist = None, []
    for _ in range(epochs):
        perm = rng.permutation(len(y))
        for i in range(0, len(y), batch):
            idx = perm[i:i + batch]
            _, Xs, Zs = forward(params, X[idx], act)
            grads = [loss_scale * g for g in backward(params, Xs, Zs, y[idx], act)]
            state = step(params, grads, state, eta)
        hist.append(logistic_loss(forward(params, X, act)[0], y))
    return params, hist


if __name__ == "__main__":
    rng = np.random.default_rng(567)
    data = {}
    for name, gen in (("xor", make_xor), ("rings", make_rings)):
        data[name] = gen(400, rng) + gen(1000, rng)       # (Xtr, ytr, Xva, yva)

    # ---- 1.1 ----
    print("== 1.1 ==")
    for act in ("tanh", "sigmoid", "identity"):
        print(f"gradient check, sizes [3, 5, 4, 1], {act:>8}: max relative error = "
              f"{grad_check([3, 5, 4, 1], act, np.random.default_rng(1)):.2e}")

    # ---- 1.2 ----
    print("== 1.2 ==")
    Xtr, ytr, Xva, yva = data["xor"]
    SIZES = [2, 16, 16, 1]
    runs = {}
    for name, step, eta in (("sgd", sgd_step, 0.05), ("momentum", momentum_step, 0.05),
                            ("adam", adam_step, 0.005)):
        for scale in (1.0, 0.01):
            params, hist = train(SIZES, "relu", Xtr, ytr, step, eta, 100, loss_scale=scale)
            runs[name, scale] = hist
            print(f"{name:>9}, eta = {eta:<5}, loss x {scale:<4}: train loss after epoch 1/10/100 = "
                  f"{hist[0]:.4f} / {hist[9]:.4f} / {hist[99]:.4f},  "
                  f"val error = {error_rate(forward(params, Xva, 'relu')[0], yva):.3f}")
    plt.figure(figsize=(6, 4))
    for (name, scale), hist in runs.items():
        plt.plot(hist, {"sgd": "C0", "momentum": "C1", "adam": "C2"}[name],
                 ls="-" if scale == 1.0 else "--", label=f"{name}, loss x {scale:g}")
    plt.yscale("log"); plt.xlabel("epoch"); plt.ylabel("training loss (log scale)")
    plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig("optimizers.pdf"); plt.close()

    # ---- 1.3 ----
    print("== 1.3 ==")
    for act in ("identity", "relu", "tanh"):
        line = f"{act:>8}:"
        for dname in ("xor", "rings"):
            Xtr, ytr, Xva, yva = data[dname]
            params, hist = train(SIZES, act, Xtr, ytr, adam_step, 0.005, 100)
            line += (f"  {dname}: train loss {hist[-1]:.4f}, "
                     f"val error {error_rate(forward(params, Xva, act)[0], yva):.3f};")
        print(line)

    # ---- 1.4 ----
    print("== 1.4 ==")
    Xtr, ytr, Xva, yva = data["rings"]
    DEEP = [2] + [16] * 8 + [1]
    for act in ("sigmoid", "relu"):
        params = init_params(DEEP, np.random.default_rng(0))
        _, Xs, Zs = forward(params, Xtr, act)
        grads = backward(params, Xs, Zs, ytr, act)
        norms = [np.linalg.norm(g) for g in grads[0::2]]
        print(f"{act:>8}: ||dW_l|| at initialization, l = 1..9: " + " ".join(f"{v:.1e}" for v in norms))
        params, hist = train(DEEP, act, Xtr, ytr, momentum_step, 0.05, 100)
        print(f"          momentum, 100 epochs: train loss after epoch 1/10/100 = "
              f"{hist[0]:.4f} / {hist[9]:.4f} / {hist[99]:.4f},  "
              f"val error = {error_rate(forward(params, Xva, act)[0], yva):.3f}")

    # ---- 1.5 ----
    print("== 1.5 ==")
    params, hist = train([2, 16, 2, 1], "tanh", Xtr, ytr, adam_step, 0.005, 200)
    logits, Xs, _ = forward(params, Xva, "tanh")
    print(f"sizes [2, 16, 2, 1], tanh: train loss = {hist[-1]:.4f}, val error = {error_rate(logits, yva):.3f}")
    print(f"output layer: w = {params[4][:, 0]}, b = {params[5][0]:.3f}")
    fig, ax = plt.subplots(1, 2, figsize=(8.5, 4))
    for a, F, name in ((ax[0], Xva, "input space $(x_1, x_2)$"),
                       (ax[1], Xs[2], "learned features $x^{(2)}$ (last hidden layer)")):
        a.scatter(F[yva == 0, 0], F[yva == 0, 1], s=5, c="C0", label="class 0")
        a.scatter(F[yva == 1, 0], F[yva == 1, 1], s=5, c="C3", label="class 1")
        a.set_title(name, fontsize=9)
    w, b = params[4][:, 0], params[5][0]
    u = np.linspace(-1, 1, 2)
    ax[1].plot(u, -(w[0] * u + b) / w[1], "k--", lw=1, label="output layer's boundary")
    ax[1].set_xlim(-1.05, 1.05); ax[1].set_ylim(-1.05, 1.05)
    ax[1].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig("feature_map.pdf"); plt.close()

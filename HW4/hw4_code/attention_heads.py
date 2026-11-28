"""CSCI 567 HW4, Problem 3: a two-layer attention circuit built by hand.

Fill in every function marked TODO. Allowed packages: numpy, matplotlib only.
Run from this directory:  python attention_heads.py
Do not change the seeds, sizes, or the reporting code at the bottom.

The task ("repeat"): a sequence is BOS, then L distinct random letters, then the same
L letters again.  In the second half the next letter is determined by the first half.
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

N_LETTERS = 12
VOCAB = N_LETTERS + 1          # token 0 is BOS, tokens 1..12 are letters
L = 6                          # letters per half
T = 2 * L + 1                  # sequence length, BOS included
BOS = 0

# Each token is a row vector of dimension D made of four blocks:
#   TOK  : one-hot of the token                      (filled by embed)
#   PREV : scratch space, zero at the input          (layer 1 writes here)
#   OUT  : scratch space, zero at the input          (layer 2 writes here)
#   POS  : one-hot of the position 0..T-1            (filled by embed)
TOK = slice(0, VOCAB)
PREV = slice(VOCAB, 2 * VOCAB)
OUT = slice(2 * VOCAB, 3 * VOCAB)
POS = slice(3 * VOCAB, 3 * VOCAB + T)
D = 3 * VOCAB + T


def make_sequences(n, rng, n_half=L, bos=True):
    """PROVIDED. n sequences, shape (n, 2*n_half + 1) with BOS (or (n, 2*n_half) without)."""
    seqs = []
    for _ in range(n):
        half = rng.permutation(N_LETTERS)[:n_half] + 1
        seqs.append(np.concatenate(([BOS] if bos else [], half, half)))
    return np.array(seqs, dtype=int)


def embed(seq, use_pos=True):
    """PROVIDED. Token ids (length <= T) -> X of shape (len(seq), D)."""
    X = np.zeros((len(seq), D))
    X[np.arange(len(seq)), seq] = 1.0
    if use_pos:
        X[np.arange(len(seq)), POS.start + np.arange(len(seq))] = 1.0
    return X


# ============================================================
# Problem 3.1: attention
# ============================================================

def attention_weights(Q, K, causal):
    """P = softmax(Q K^T / sqrt(D_K) + M), softmax over each ROW, D_K = Q.shape[1].
    If causal, M[t, s] = -inf for s > t (and 0 otherwise); else M = 0.
    Subtract each row's max before exponentiating. Returns P, shape (T, T)."""
    # TODO: implement
    D_K = Q.shape[1]
    scores = Q @ K.T / np.sqrt(D_K)

    if causal:
        for t in range(scores.shape[0]):
            scores[t, t + 1:] = -np.inf
    
    scores = scores - np.max(scores, axis=1, keepdims=True)
    P = np.exp(scores)

    return P / np.sum(P, axis=1, keepdims=True)


def attention_layer(X, W_Q, W_K, W_V, causal=True):
    """One attention head with a residual connection: return (X + P V, P), where
    Q = X W_Q, K = X W_K, V = X W_V and P = attention_weights(Q, K, causal).
    Here W_V is D x D, so that P V can be added to X."""
    # TODO: implement
    Q = X @ W_Q
    K = X @ W_K
    V = X @ W_V
    
    P = attention_weights(Q, K, causal)

    return X + P @ V, P


# ============================================================
# Problem 3.2: the counting baseline
# ============================================================

def bigram_fit(seqs):
    """PROVIDED. Order-1 Markov model by counting, with add-one smoothing.
    Return the VOCAB x VOCAB matrix A with
        A[a, b] = (count of token a immediately followed by token b, over all sequences, + 1)
                  / (count of token a followed by anything + VOCAB)."""
    C = np.ones((VOCAB, VOCAB))
    np.add.at(C, (seqs[:, :-1].ravel(), seqs[:, 1:].ravel()), 1.0)
    return C / C.sum(axis=1, keepdims=True)


def bigram_predict(A, seq):
    """PROVIDED. Most likely next token after each position of seq under A: shape (len(seq),)."""
    return np.argmax(A[seq], axis=1)


# ============================================================
# Problems 3.3 and 3.4: the two heads
# ============================================================

def previous_token_head(beta):
    """PROVIDED. Layer 1. Return (W_Q, W_K, W_V) with shapes (D, T), (D, T), (D, D) such that
      - the score of query position t against key position s is beta / sqrt(T) if
        s = t - 1 and 0 otherwise (position 0 has no previous position: all its scores
        are 0);
      - the value of position s carries the token of position s, written into the PREV
        block (and nothing else).
    Use only the POS block for W_Q and W_K. Index with the slices TOK, PREV, OUT, POS,
    e.g. W[POS, :] is the T x T part of a (D, T) matrix that reads the POS block."""
    W_Q, W_K, W_V = np.zeros((D, T)), np.zeros((D, T)), np.zeros((D, D))
    W_Q[POS, :] = beta * np.eye(T, k=-1)      # row t of the block is e_{t-1}
    W_K[POS, :] = np.eye(T)
    W_V[TOK, PREV] = np.eye(VOCAB)
    return W_Q, W_K, W_V


def match_and_copy_head(beta):
    """Layer 2 (its input is layer 1's output). Return (W_Q, W_K, W_V) with shapes
    (D, VOCAB), (D, VOCAB), (D, D) such that
      - the score of query position t against key position s is beta / sqrt(VOCAB) times
        [the PREV block of s] . [the TOK block of t]  (so it is large when the token
        BEFORE s equals the token AT t);
      - the value of position s carries the token of position s, written into the OUT
        block (and nothing else).
    Same pattern as previous_token_head: each of the three matrices is zero except for
    one identity block. Decide which block each one reads (and, for W_V, writes)."""
    # TODO: implement
    W_Q, W_K, W_V = np.zeros((D, VOCAB)), np.zeros((D, VOCAB)), np.zeros((D, D))
    W_Q[TOK, :] = beta * np.eye(VOCAB)
    W_K[PREV, :] = np.eye(VOCAB)
    W_V[TOK, OUT] = np.eye(VOCAB)
    
    return W_Q, W_K, W_V


def run_circuit(seq, beta, use_pos=True):
    """PROVIDED. Run both layers. Returns (out, P1, P2): out[t] is the OUT block at
    position t, a distribution over the VOCAB tokens: the circuit's prediction for the
    token at position t + 1."""
    X0 = embed(seq, use_pos)
    X1, P1 = attention_layer(X0, *previous_token_head(beta))
    X2, P2 = attention_layer(X1, *match_and_copy_head(beta))
    return X2[:, OUT], P1, P2


def evaluate(seqs, predict_fn, first):
    """PROVIDED. Accuracy and mean probability of the correct next token, over positions
    t = first, ..., len-2 (the second half, where the next token is determined).
    predict_fn(seq) returns a (len(seq), VOCAB) array of scores."""
    acc, conf = [], []
    for seq in seqs:
        out = predict_fn(seq)
        t = np.arange(first, len(seq) - 1)
        acc.append(np.argmax(out[t], axis=1) == seq[t + 1])
        conf.append(out[t, seq[t + 1]])
    return float(np.mean(acc)), float(np.mean(conf)), np.mean(acc, axis=0)


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)

    # ---- 3.1: the lecture's worked example ----
    print("== 3.1 ==")
    Q = np.array([[1.0, 2, 0, 1], [0, 1, 2, 1]])
    K = np.array([[1.0, 1, 0, 1], [2, 0, 1, 0]])
    print("P (no mask):\n", attention_weights(Q, K, causal=False))
    print("P (causal):\n", attention_weights(Q, K, causal=True))
    rng = np.random.default_rng(0)
    Xr = rng.normal(size=(5, D))
    Yr, Pr = attention_layer(Xr, 0.3 * rng.normal(size=(D, 7)), 0.3 * rng.normal(size=(D, 7)),
                             0.1 * rng.normal(size=(D, D)))
    print(f"random layer: output shape {Yr.shape}, rows of P sum to {Pr.sum(axis=1)}, "
          f"checksum {np.abs(Yr).sum():.4f}")

    # ---- 3.2: counting ----
    print("== 3.2 ==")
    rng = np.random.default_rng(567)
    train = make_sequences(5000, rng)
    test = make_sequences(500, rng)
    A = bigram_fit(train)
    print(f"A[1, 1] = {A[1, 1]:.5f}, A[1, 2] = {A[1, 2]:.5f}, A[0, 0] = {A[0, 0]:.5f}")
    acc, conf, _ = evaluate(test, lambda s: A[s], first=L + 1)
    print(f"bigram model, second half: accuracy = {acc:.3f}, mean prob of correct token = {conf:.3f}"
          f"   (1/{N_LETTERS - 1} = {1 / (N_LETTERS - 1):.3f})")

    # ---- 3.3: previous-token head ----
    print("== 3.3 ==")
    BETA = 100.0
    seq = test[0]
    print("sequence:", seq)
    X0 = embed(seq)
    X1, P1 = attention_layer(X0, *previous_token_head(BETA))
    target = np.eye(T, k=-1); target[0, 0] = 1.0
    print(f"max |P1 - previous-token pattern| = {np.abs(P1 - target).max():.2e}")
    prev_tok = np.concatenate(([seq[0]], seq[:-1]))
    print("PREV block decodes to the previous token at every position:",
          bool(np.all(np.argmax(X1[:, PREV], axis=1) == prev_tok)))
    X1n, P1n = attention_layer(embed(seq, use_pos=False), *previous_token_head(BETA))
    print("without the POS block, row 4 of P1 =", P1n[4, :6])

    # ---- 3.4: the full circuit ----
    print("== 3.4 ==")
    acc, conf, per_pos = evaluate(test, lambda s: run_circuit(s, BETA)[0], first=L + 1)
    print(f"circuit, beta = {BETA:g}: accuracy = {acc:.3f}, mean prob of correct token = {conf:.3f}")
    test_nb = make_sequences(500, np.random.default_rng(1), bos=False)
    acc, conf, per_pos = evaluate(test_nb, lambda s: run_circuit(s, BETA)[0], first=L)
    print(f"no BOS: accuracy = {acc:.3f}; by position t = {L}..{2 * L - 2}: {per_pos}")
    s_nb = test_nb[0]
    out_nb, _, P2_nb = run_circuit(s_nb, BETA)
    print("   example without BOS:", s_nb, f"\n   row {L} of P2 =", P2_nb[L, :L + 1])

    out, P1, P2 = run_circuit(seq, BETA)
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    for a, P, name in zip(ax, (P1, P2), ("layer 1: previous-token head", "layer 2: match-and-copy head")):
        a.imshow(P, cmap="Blues", vmin=0, vmax=1)
        a.set_xticks(range(T)); a.set_xticklabels(seq, fontsize=7)
        a.set_yticks(range(T)); a.set_yticklabels(seq, fontsize=7)
        a.set_xlabel("key position $s$ (token shown)"); a.set_ylabel("query position $t$ (token shown)")
        a.set_title(name, fontsize=9)
    plt.tight_layout()
    plt.savefig("attention_patterns.pdf")
    plt.close()

    # ---- 3.5: sharpness, and other lengths ----
    print("== 3.5 ==")
    print(f"{'beta':>6} {'accuracy':>9} {'mean prob':>10} {'P1[6,5]':>9} {'formula':>9}")
    for beta in (1.0, 3.0, 10.0, 20.0, 30.0, 100.0):
        acc, conf, _ = evaluate(test, lambda s: run_circuit(s, beta)[0], first=L + 1)
        _, P1b, _ = run_circuit(seq, beta)
        e = np.exp(beta / np.sqrt(T))
        print(f"{beta:6g} {acc:9.3f} {conf:10.3f} {P1b[6, 5]:9.4f} {e / (e + 6):9.4f}")
    for n_half in (2, 4, 6):
        other = make_sequences(500, np.random.default_rng(7), n_half=n_half)
        acc, conf, _ = evaluate(other, lambda s: run_circuit(s, BETA)[0], first=n_half + 1)
        print(f"same weights, L = {n_half}: accuracy = {acc:.3f}")

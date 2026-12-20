import numpy as np


def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def self_attention(X, Wq, Wk, Wv, causal=False):
    Q = X @ Wq
    K = X @ Wk
    V = X @ Wv

    d_k = K.shape[-1]

    scores = (Q @ K.T) / np.sqrt(d_k)

    if causal:
        mask = np.triu(
            np.ones(scores.shape, dtype=bool),
            k=1
        )
        scores = np.where(mask, -np.inf, scores)

    weights = softmax(scores)

    output = weights @ V

    return output, weights


X = np.array([
    [1.0, 0.0, 1.0],
    [0.0, 2.0, 0.0],
    [1.0, 1.0, 0.0],
    [0.0, 1.0, 2.0]
])

rng = np.random.default_rng(42)

Wq = rng.standard_normal((3, 3))
Wk = rng.standard_normal((3, 3))
Wv = rng.standard_normal((3, 3))

output, weights = self_attention(
    X, Wq, Wk, Wv, causal=False
)

np.set_printoptions(precision=4, suppress=True)

print("Input shape:", X.shape)

print("\nAttention weights:")
print(weights)

print("\nOutput:")
print(output)

print("\nRow sums:")
print(weights.sum(axis=-1))
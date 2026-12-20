import numpy as np


def softmax(logits):
    exp_logits = np.exp(logits - np.max(logits))
    return exp_logits / np.sum(exp_logits)


def temperature_sampling(logits, temperature=1.0):
    if temperature < 0:
        raise ValueError("Temperature cannot be negative")

    if temperature == 0:
        probs = np.zeros(len(logits))
        probs[np.argmax(logits)] = 1.0
        return probs

    return softmax(logits / temperature)


def top_k_sampling(probs, k):
    if not 1 <= k <= len(probs):
        raise ValueError("Invalid value of k")

    indices = np.argsort(probs)[::-1][:k]

    filtered = np.zeros_like(probs)
    filtered[indices] = probs[indices]

    return filtered / filtered.sum()


def top_p_sampling(probs, p):
    if not 0 < p <= 1:
        raise ValueError("p must be between 0 and 1")

    sorted_indices = np.argsort(probs)[::-1]
    sorted_probs = probs[sorted_indices]

    cumulative = np.cumsum(sorted_probs)

    cutoff = np.searchsorted(cumulative, p)
    selected = sorted_indices[:cutoff + 1]

    filtered = np.zeros_like(probs)
    filtered[selected] = probs[selected]

    return filtered / filtered.sum()


tokens = ["New", "Delhi", "Mumbai", "Pune", "Other"]

logits = np.array([4.0, 2.5, 1.5, 1.0, 0.5])

np.set_printoptions(precision=4, suppress=True)

print("Tokens:", tokens)
print("Logits:", logits)

print("\nTemperature experiments:")

for temp in [0, 0.2, 0.5, 1.0, 2.0]:
    probs = temperature_sampling(logits, temp)
    print(f"Temperature {temp}: {probs}")


probs = temperature_sampling(logits, 1.0)

print("\nTop-k (k=3):")
print(top_k_sampling(probs, 3))

print("\nTop-p (p=0.9):")
print(top_p_sampling(probs, 0.9))


rng = np.random.default_rng(42)

print("\nRandomly sampled tokens:")

for _ in range(10):
    token = rng.choice(tokens, p=probs)
    print(token, end=" ")

print()
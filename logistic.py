import numpy as np


def logistic_keygen(x0, r, size, transient=1000, seed=None):

    if seed is not None:
        np.random.seed(seed)

    x = np.float64(x0)

    for _ in range(transient):
        x = r * x * (1 - x)

    seq = np.empty(size, dtype=np.float64)

    for i in range(size):
        x = r * x * (1 - x)
        seq[i] = x

    key = np.floor(seq * 256) % 256
    return key.astype(np.uint8)
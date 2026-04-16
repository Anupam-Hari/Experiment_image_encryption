import numpy as np

def permute_image(image, keystream):
    flat = image.flatten()

    # generate permutation indices from keystream
    perm = np.argsort(keystream[:flat.size])

    permuted = flat[perm]
    return permuted.reshape(image.shape)

def reverse_permute_image(image, keystream):
    flat = image.flatten()

    perm = np.argsort(keystream[:flat.size])
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(perm))

    restored = flat[inv]
    return restored.reshape(image.shape)
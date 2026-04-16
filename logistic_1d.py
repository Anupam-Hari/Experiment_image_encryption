import numpy as np
from logistic import logistic_keygen


class Logistic1D(BaseEncryption):

    def __init__(self, x0, r, transient=1000, seed=None):
        self.x0 = x0
        self.r = r
        self.transient = transient
        self.seed = seed

    def encrypt(self, img):

        h, w = img.shape
        key = logistic_keygen(
            self.x0,
            self.r,
            h * w,
            transient=self.transient,
            seed=self.seed
        )

        key = key.reshape((h, w))

        return np.bitwise_xor(img, key)

    def decrypt(self, img):
        return self.encrypt(img)  # XOR symmetry
import numpy as np

from keygen.seed_derivation import derive_seed_sha512, split_seed
from chaotic_maps.coupled_3d_uint64 import initialize_state
from encryption.block_processor import encrypt_block, decrypt_block


# ------------------------------------------------------------------
# Utility: Split Image into Blocks
# ------------------------------------------------------------------
def split_into_blocks(image, block_size):
    h, w = image.shape
    blocks = []

    for i in range(0, h, block_size):
        for j in range(0, w, block_size):
            blocks.append(image[i:i+block_size, j:j+block_size])

    return blocks


def reconstruct_from_blocks(blocks, image_shape, block_size):
    h, w = image_shape
    reconstructed = np.zeros((h, w), dtype=np.uint8)

    idx = 0
    for i in range(0, h, block_size):
        for j in range(0, w, block_size):
            reconstructed[i:i+block_size, j:j+block_size] = blocks[idx]
            idx += 1

    return reconstructed


# Encryption
def encrypt_image(image, key_bytes, iv_bytes):

    BLOCK_SIZE = 8

    image = image.astype(np.uint8)

    seed = derive_seed_sha512(key_bytes, iv_bytes)
    seed_params = split_seed(seed)

    state = initialize_state(seed_params)

    c_prev = iv_bytes[-1]

    blocks = split_into_blocks(image, BLOCK_SIZE)
    encrypted_blocks = []
    all_keystream = []

    for block in blocks:
        block = block.copy()

        encrypted_block, state, ks, c_prev = encrypt_block(
            block,
            state,
            c_prev
        )

        encrypted_blocks.append(encrypted_block)

        ks_array = np.frombuffer(ks, dtype=np.uint8)
        all_keystream.append(ks_array)

    cipher_image = reconstruct_from_blocks(
        encrypted_blocks,
        image.shape,
        BLOCK_SIZE
    )

    return cipher_image


# Decryption
def decrypt_image(cipher_image, key_bytes, iv_bytes):

    BLOCK_SIZE = 8

    cipher_image = cipher_image.astype(np.uint8)

    seed = derive_seed_sha512(key_bytes, iv_bytes)
    seed_params = split_seed(seed)

    state = initialize_state(seed_params)

    c_prev = iv_bytes[-1]

    blocks = split_into_blocks(cipher_image, BLOCK_SIZE)
    decrypted_blocks = []

    for block in blocks:
        block = block.copy()

        decrypted_block, state, c_prev = decrypt_block(
            block,
            state,
            c_prev
        )

        decrypted_blocks.append(decrypted_block)

    plain_image = reconstruct_from_blocks(
        decrypted_blocks,
        cipher_image.shape,
        BLOCK_SIZE
    )

    return plain_image
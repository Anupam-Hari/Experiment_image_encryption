import numpy as np
import cv2

from keygen.keystream_generator import generate_keystream, generate_control_stream
from permutation.hybrid_collision import (
    encrypt_hybrid_collision,
    decrypt_hybrid_collision
)
from permutation.dynamic_scan import select_scan_mode, scan_indices
from diffusion.stateless_diffusion import (
    encrypt_stateless_diffusion_block,
    decrypt_stateless_diffusion_block
)
from diffusion.bitplane_mixing import (
    encrypt_bitplane_mix,
    decrypt_bitplane_mix
)

from permutation.permutation import permute_image, reverse_permute_image

def encrypt_block(block, state, c_prev):

    num_pixels = block.size

    flat = block.flatten().astype(np.uint16)
    flat[0] = (flat[0] + c_prev) % 256
    block = flat.reshape(block.shape).astype(np.uint8)

    # 1. Generate control entropy
    control, state = generate_control_stream(state, num_pixels)

    rotation_vals = control["rotation_vals"]
    collision_bits = control["collision_bits"]
    bitplane_masks = control["bitplane_masks"]

    # 2. Select scan mode
    scan_selector = rotation_vals[0]
    mode = select_scan_mode(scan_selector)
    indices = scan_indices(block.shape, mode)

    # 3. Generate keystream (moved earlier)
    keystream_bytes, state = generate_keystream(state, num_pixels)
    keystream = np.frombuffer(keystream_bytes, dtype=np.uint8)

    # 4. Permutation layer (NEW)
    block = permute_image(block, keystream)
    # cv2.imshow("After permutation", block)
    # cv2.waitKey(0)

    # 5. Hybrid collision (spatial)
    # block = encrypt_hybrid_collision(block, collision_bits)
    # cv2.imshow("After hybrid collision", block)
    # cv2.waitKey(0)

    # 6. Stateless keyed diffusion
    block = encrypt_stateless_diffusion_block(
        block,
        keystream,
        rotation_vals,
        indices
    )

    # cv2.imshow("After diffusion", block)
    # cv2.waitKey(0)

    # # 7. Bitplane adaptive mixing
    # block = encrypt_bitplane_mix(
    #     block,
    #     rotation_vals,
    #     bitplane_masks,
    # )
    # cv2.imshow("After bitplane mixing", block)
    # cv2.waitKey(0)
    return block, state, keystream, block.flatten()[-1]

def decrypt_block(block, state, c_prev):

    num_pixels = block.size

    # 1. Generate control entropy
    control, state = generate_control_stream(state, num_pixels)

    rotation_vals = control["rotation_vals"]
    collision_bits = control["collision_bits"]
    bitplane_masks = control["bitplane_masks"]

    # 2. Select scan mode
    scan_selector = rotation_vals[0]
    mode = select_scan_mode(scan_selector)
    indices = scan_indices(block.shape, mode)

    # 3. Generate keystream (same position as encryption)
    keystream_bytes, state = generate_keystream(state, num_pixels)
    keystream = np.frombuffer(keystream_bytes, dtype=np.uint8)

    # 4. Reverse bitplane mixing
    # block = decrypt_bitplane_mix(
    #     block,
    #     rotation_vals,
    #     bitplane_masks,
    # )

    # 5. Reverse stateless diffusion
    block = decrypt_stateless_diffusion_block(
        block,
        keystream,
        rotation_vals,
        indices
    )

    # # 6. Reverse hybrid collision
    # block = decrypt_hybrid_collision(block, collision_bits)

    # 7. Reverse permutation
    block = reverse_permute_image(block, keystream)

    # # 8. Remove chaining
    # flat = block.flatten().astype(np.int32)
    # flat[0] = (flat[0] - c_prev) % 256
    # block = flat.reshape(block.shape).astype(np.uint8)

    return block, state, block.flatten()[-1]
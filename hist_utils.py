import numpy as np
from typing import Dict

def calculate_hist_of_img(
    img_array: np.ndarray,
    return_normalized: bool
) -> Dict:
    H, W = img_array.shape
    total_pixels = H * W

    img_flat = img_array.flatten()
    img_flat.sort()

    hist = dict()
    i = 0
    while i < len(img_flat):
        current_value = img_flat[i]
        count = 0
        while i < len(img_flat) and img_flat[i] == current_value:
            count += 1
            i += 1
        hist[current_value] = count

    if return_normalized:
        for k in hist:
            hist[k] /= total_pixels

    return hist


def apply_hist_modification_transform(
    img_array: np.ndarray,
    modification_transform: Dict
) -> np.ndarray:
    H, W = img_array.shape
    modified_img = np.zeros((H, W), dtype=img_array.dtype)

    for i in range(H):
        for j in range(W):
            val = img_array[i, j]
            modified_img[i, j] = modification_transform.get(val, 0)  # default=0 αν δεν υπάρχει mapping

    return modified_img
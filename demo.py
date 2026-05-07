import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from typing import Dict

from hist_utils import (calculate_hist_of_img, apply_hist_modification_transform)
from hist_modif import (perform_hist_modification, perform_hist_eq, perform_hist_matching)

def load_image_as_array(filename: str) -> np.ndarray:
    img = Image.open(filename).convert("L")
    img_array = np.array(img).astype(float) / 255.0
    return img_array

img_array_input = load_image_as_array("input_img.jpg")
img_array_ref = load_image_as_array("ref_img.jpg")


matched_images = {
    "Greedy Matched": perform_hist_matching(img_array_input, img_array_ref, mode="greedy"),
    "Non-Greedy Matched": perform_hist_matching(img_array_input, img_array_ref, mode="non-greedy"),
    "Post-Disturbance Matched": perform_hist_matching(img_array_input, img_array_ref, mode="post-disturbance"),
}


equalized_images = {
    "Greedy Equalized": perform_hist_eq(img_array_input, mode="greedy"),
    "Non-Greedy Equalized": perform_hist_eq(img_array_input, mode="non-greedy"),
    "Post-Disturbance Equalized": perform_hist_eq(img_array_input, mode="post-disturbance"),
}


def plot_images_with_histograms(images_dict, title: str, original_img: np.ndarray):
    n_cols = len(images_dict) + 1
    fig, axes = plt.subplots(2, n_cols, figsize=(5 * n_cols, 10))
    fig.suptitle(title, fontsize=22)
    fig.tight_layout(pad=4.0, rect=[0, 0.03, 1, 0.95])
    
    all_images = {"Original": original_img}
    all_images.update(images_dict)
    
    for idx, (img_title, img_array) in enumerate(all_images.items()):

        axes[0, idx].imshow(img_array, cmap="gray", vmin=0, vmax=1)
        axes[0, idx].set_title(img_title, fontsize=14)
        axes[0, idx].axis("off")

        hist_dict = calculate_hist_of_img(img_array, return_normalized=False)
        x = list(hist_dict.keys())
        y = list(hist_dict.values())
        
        axes[1, idx].bar(x, y, width=0.003, color="black")
        axes[1, idx].set_title(f"Histogram", fontsize=12)
        axes[1, idx].set_xlabel("Pixel Intensity")
        axes[1, idx].set_ylabel("Frequency")
        axes[1, idx].set_xlim(0, 1)

    plt.show()

plot_images_with_histograms(matched_images, title="Matching Input Image to Reference Image Histogram", original_img=img_array_input)

plot_images_with_histograms(equalized_images, title="Histogram Equalization of Input Image", original_img=img_array_input)



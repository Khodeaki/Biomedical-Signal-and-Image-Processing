from pathlib import Path
DATA = Path(__file__).resolve().parents[2] / "data"

import numpy as np
import cv2
import matplotlib.pyplot as plt

# Load image
path = str(DATA / "Metacarpal_fracture.png")
I = cv2.imread(path, 0)

def get_sharpened(image, k_size, sigma, alpha):
    # Gaussian Blur
    B = cv2.GaussianBlur(image.astype(np.float64), (k_size, k_size), sigma)
    # Detail extraction
    D = image.astype(np.float64) - B
    # Sharpening formula
    I_sharp = B + (1.0 + alpha) * D
    return np.clip(I_sharp, 0, 255).astype(np.uint8)

# Parameters to test
k_sizes = [5, 7]
sigmas = [0.8, 3.0]
alphas = [0.6, 1.2, 3.0]

# Visualization: We will show a few key combinations
fig, axes = plt.subplots(len(k_sizes) * len(sigmas), len(alphas), figsize=(15, 12))
plt.subplots_adjust(hspace=0.4)

row = 0
for k in k_sizes:
    for s in sigmas:
        for col, a in enumerate(alphas):
            res = get_sharpened(I, k, s, a)
            
            # Optional: Crop to Fracture ROI for better visibility
            # res_roi = res[150:350, 150:350] # Example coordinates
            
            axes[row, col].imshow(res, cmap='gray')
            axes[row, col].set_title(f"K={k}x{k}, σ={s}, α={a}")
            axes[row, col].axis('off')
        row += 1

plt.show()

from pathlib import Path
DATA = Path(__file__).resolve().parents[2] / "data"

import numpy as np
import cv2
import matplotlib.pyplot as plt

def anisotropic_diffusion_step(I, kappa=15, delta_t=0.2):
    """One iteration of Anisotropic Diffusion."""
    # (a) Finite differences
    grad_N = np.roll(I, -1, axis=0) - I
    grad_S = np.roll(I, 1, axis=0) - I
    grad_E = np.roll(I, -1, axis=1) - I
    grad_W = np.roll(I, 1, axis=1) - I
    
    # (b) Conductance coefficients c(s) = exp(-(s/kappa)^2)
    cN = np.exp(-(grad_N / kappa)**2)
    cS = np.exp(-(grad_S / kappa)**2)
    cE = np.exp(-(grad_E / kappa)**2)
    cW = np.exp(-(grad_W / kappa)**2)
    
    # Update image
    return I + delta_t * (cN*grad_N + cS*grad_S + cE*grad_E + cW*grad_W)


image_paths = [
    str(DATA / "MRI_1.png"),
    str(DATA / "MRI_2.png")
]

for path in image_paths:
    # Load original image in grayscale
    img_orig = cv2.imread(path, 0)
    if img_orig is None:
        print(f"Error: Could not load image at {path}")
        continue
    
    img_name = "Brain MRI" if "MRI_1" in path else "MRI_2"
    I_float = img_orig.astype(np.float64)
    
    # Store results
    results = {0: img_orig}
    
    # Iterative processing
    for k in range(1, 31):
        I_float = anisotropic_diffusion_step(I_float)
        if k == 15 or k == 30:
            results[k] = np.clip(I_float, 0, 255).astype(np.uint8)
    
    # Visualization
    plt.figure(figsize=(15, 5))
    plt.suptitle(f"Anisotropic Diffusion Results: {img_name}", fontsize=16)
    
    plt.subplot(1, 3, 1)
    plt.imshow(results[0], cmap='gray')
    plt.title("Original Image")
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(results[15], cmap='gray')
    plt.title("N = 15 Iterations")
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.imshow(results[30], cmap='gray')
    plt.title("N = 30 Iterations")
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

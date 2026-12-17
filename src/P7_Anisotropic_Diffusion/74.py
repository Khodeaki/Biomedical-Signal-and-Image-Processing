from pathlib import Path
DATA = Path(__file__).resolve().parents[2] / "data"

import numpy as np
import cv2
import matplotlib.pyplot as plt

def anisotropic_diffusion_step(I, kappa=15, delta_t=0.2):
    # Finite differences
    grad_N = np.roll(I, -1, axis=0) - I
    grad_S = np.roll(I, 1, axis=0) - I
    grad_E = np.roll(I, -1, axis=1) - I
    grad_W = np.roll(I, 1, axis=1) - I
    
    # Conductance coefficients
    cN = np.exp(-(grad_N / kappa)**2)
    cS = np.exp(-(grad_S / kappa)**2)
    cE = np.exp(-(grad_E / kappa)**2)
    cW = np.exp(-(grad_W / kappa)**2)
    
    return I + delta_t * (cN*grad_N + cS*grad_S + cE*grad_E + cW*grad_W)


image_paths = [
    str(DATA / "MRI_1.png"),
    str(DATA / "spine_MRI_image.jpg")
]

for path in image_paths:
    img = cv2.imread(path, 0)
    if img is None: continue
    
    img_name = "Brain MRI" if "MRI_1" in path else "Spine MRI"
    I_curr = img.astype(np.float64)
    
    results = {0: img}
    
    
    for n in range(1, 31):
        I_curr = anisotropic_diffusion_step(I_curr)
        if n == 15 or n == 30:
            results[n] = np.clip(I_curr, 0, 255).astype(np.uint8)
            
    
    plt.figure(figsize=(15, 5))
    plt.suptitle(f"Results for {img_name}", fontsize=14)
    titles = ["Original", "N = 15", "N = 30"]
    for i, n in enumerate([0, 15, 30]):
        plt.subplot(1, 3, i+1)
        plt.imshow(results[n], cmap='gray')
        plt.title(titles[i])
        plt.axis('off')
    plt.show()

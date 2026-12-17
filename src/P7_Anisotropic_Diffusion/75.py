from pathlib import Path
DATA = Path(__file__).resolve().parents[2] / "data"

import numpy as np
import cv2
import matplotlib.pyplot as plt

def calculate_psnr(original, filtered):
    mse = np.mean((original.astype(np.float64) - filtered.astype(np.float64)) ** 2)
    if mse == 0: return float('inf')
    return 20 * np.log10(255.0 / np.sqrt(mse))

def calculate_snr(original, filtered):
    signal_power = np.mean(original.astype(np.float64) ** 2)
    noise_power = np.mean((original.astype(np.float64) - filtered.astype(np.float64)) ** 2)
    if noise_power == 0: return float('inf')
    return 10 * np.log10(signal_power / noise_power)

def anisotropic_diffusion(img, N=30, kappa=15, delta_t=0.2):
    I = img.astype(np.float64)
    for _ in range(N):
        grad_N = np.roll(I, -1, axis=0) - I
        grad_S = np.roll(I, 1, axis=0) - I
        grad_E = np.roll(I, -1, axis=1) - I
        grad_W = np.roll(I, 1, axis=1) - I
        
        cN = np.exp(-(grad_N/kappa)**2)
        cS = np.exp(-(grad_S/kappa)**2)
        cE = np.exp(-(grad_E/kappa)**2)
        cW = np.exp(-(grad_W/kappa)**2)
        
        I += delta_t * (cN*grad_N + cS*grad_S + cE*grad_E + cW*grad_W)
    return np.clip(I, 0, 255).astype(np.uint8)


image_paths = [
    str(DATA / "MRI_1.png"),
    str(DATA / "spine_MRI_image.jpg")
]

for path in image_paths:
    img_orig = cv2.imread(path, 0)
    if img_orig is None: continue
    
    img_name = "Brain (MRI_1)" if "MRI_1" in path else "Spine MRI"
    print(f"\n--- Results for {img_name} ---")
    
  
    filters = {
        "Mean": cv2.blur(img_orig, (3, 3)),
        "Gaussian": cv2.GaussianBlur(img_orig, (5, 5), 1.0),
        "Bilateral": cv2.bilateralFilter(img_orig, 9, 75, 75),
        "Anisotropic": anisotropic_diffusion(img_orig, N=30)
    }
    
    
    print(f"{'Filter Type':<15} | {'SNR (dB)':<10} | {'PSNR (dB)':<10}")
    print("-" * 40)
    
    for name, filtered_img in filters.items():
        snr = calculate_snr(img_orig, filtered_img)
        psnr = calculate_psnr(img_orig, filtered_img)
        print(f"{name:<15} | {snr:<10.2f} | {psnr:<10.2f}")
        
   
    plt.figure(figsize=(15, 4))
    plt.subplot(1, 3, 1); plt.imshow(img_orig, cmap='gray'); plt.title("Original")
    plt.subplot(1, 3, 2); plt.imshow(filters['Bilateral'], cmap='gray'); plt.title("Bilateral")
    plt.subplot(1, 3, 3); plt.imshow(filters['Anisotropic'], cmap='gray'); plt.title("Anisotropic")
    plt.show()

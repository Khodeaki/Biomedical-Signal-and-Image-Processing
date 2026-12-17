from pathlib import Path
DATA = Path(__file__).resolve().parents[2] / "data"

import numpy as np
np.random.seed(42)
import cv2
import os

# --- 1. Manual Implementation of Filters ---
def apply_mean_filter(image, kernel_size=3):
    pad = kernel_size // 2
    padded_img = np.pad(image, pad, mode='reflect')
    output = np.zeros_like(image)
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            output[i, j] = np.mean(padded_img[i:i+kernel_size, j:j+kernel_size])
    return output

def apply_gaussian_filter(image, kernel_size=3, sigma=1.0):
    ax = np.linspace(-(kernel_size // 2), kernel_size // 2, kernel_size)
    gauss = np.exp(-np.square(ax) / (2 * np.square(sigma)))
    kernel = np.outer(gauss, gauss)
    kernel /= np.sum(kernel)
    pad = kernel_size // 2
    padded_img = np.pad(image, pad, mode='reflect')
    output = np.zeros_like(image, dtype=float)
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            output[i, j] = np.sum(padded_img[i:i+kernel_size, j:j+kernel_size] * kernel)
    return output.astype(np.uint8)

def apply_median_filter(image, kernel_size=3):
    pad = kernel_size // 2
    padded_img = np.pad(image, pad, mode='reflect')
    output = np.zeros_like(image)
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            output[i, j] = np.median(padded_img[i:i+kernel_size, j:j+kernel_size])
    return output

# --- 2. Evaluation Metrics ---
def calculate_metrics(original, filtered):
    # Ensure images are the same size
    if original.shape != filtered.shape:
        filtered = cv2.resize(filtered, (original.shape[1], original.shape[0]))
    
    orig = original.astype(np.float64)
    filt = filtered.astype(np.float64)
    mse = np.mean((orig - filt) ** 2)
    if mse == 0: return 100.0, 100.0
    psnr = 20 * np.log10(255.0 / np.sqrt(mse))
    signal_power = np.mean(orig ** 2)
    snr = 10 * np.log10(signal_power / mse)
    return snr, psnr

# --- 3. Main Execution Function ---
def run_evaluation(original_path, noisy_path, title, add_noise=False):
    img_orig = cv2.imread(original_path, 0)
    
    if add_noise:
        # For Brain: Generate artificial noise
        print(f"Generating artificial noise for {title}...")
        # Adding simple Salt & Pepper for demonstration
        noisy_img = img_orig.copy()
        prob = 0.05
        thres = 1 - prob
        for i in range(img_orig.shape[0]):
            for j in range(img_orig.shape[1]):
                rdn = np.random.random()
                if rdn < prob: noisy_img[i][j] = 0
                elif rdn > thres: noisy_img[i][j] = 255
    else:
        # For Spine: Load the provided noisy image
        noisy_img = cv2.imread(noisy_path, 0)
    
    if img_orig is None or noisy_img is None:
        print(f"Error loading images for {title}. Check paths!")
        return

    # Apply filters to the noisy image
    results = {
        "Initial Noisy": noisy_img,
        "Mean Filter": apply_mean_filter(noisy_img, 3),
        "Gaussian Filter": apply_gaussian_filter(noisy_img, 3, 1.0),
        "Median Filter": apply_median_filter(noisy_img, 3)
    }

    print(f"\n--- Results Table for {title} ---")
    print(f"{'Method':<20} | {'SNR (dB)':<10} | {'PSNR (dB)':<10}")
    print("-" * 45)
    for name, filtered in results.items():
        snr, psnr = calculate_metrics(img_orig, filtered)
        print(f"{name:<20} | {snr:<10.2f} | {psnr:<10.2f}")
        # Optional: Save results to disk
        # cv2.imwrite(f"{title}_{name}.png", filtered)

# --- Paths ---
path_brain_orig = str(DATA / "MRI_1.png")
path_spine_orig = str(DATA / "spine_MRI_image.jpg")
path_spine_noisy = str(DATA / "noisy_spine.jpg")

# --- Run ---
# Brain: We have only original, so we add noise artificially
run_evaluation(path_brain_orig, None, "Brain MRI", add_noise=True)

# Spine: We have both original and noisy, so we use them directly
run_evaluation(path_spine_orig, path_spine_noisy, "Spine MRI", add_noise=False)

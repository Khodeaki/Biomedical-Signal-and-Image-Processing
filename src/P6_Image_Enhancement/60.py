from pathlib import Path
DATA = Path(__file__).resolve().parents[2] / "data"

import numpy as np
import cv2
import matplotlib.pyplot as plt

def apply_unsharp_masking(image, sigma=1.5, alpha=1.0):
    """
    Applies Unsharp Masking to enhance edges.
    Formula: B = g * I, D = I - B, I_sharp = B + (1 + alpha) * D
    """
    # Step 1: Blur the image (B = g * I)
    # ksize=(0,0) tells OpenCV to calculate kernel size from sigma
    B = cv2.GaussianBlur(image, (0, 0), sigma)
    
    # Step 2: Extract high-frequency details (D = I - B)
    # We use float64 to allow negative values during subtraction
    I = image.astype(np.float64)
    D = I - B.astype(np.float64)
    
    # Step 3: Combine to get sharpened image (I_sharp = B + (1 + alpha) * D)
    I_sharp = B.astype(np.float64) + (1.0 + alpha) * D
    
    # Clip results to [0, 255] and convert back to uint8
    I_sharp = np.clip(I_sharp, 0, 255).astype(np.uint8)
    return I_sharp

# --- Main Execution ---
path = str(DATA / "Metacarpal_fracture.png")
original = cv2.imread(path, 0)

if original is None:
    print("Error: Could not find the image. Please check the path.")
else:
    # Test different alpha values to see the effect on fracture visibility
    enhanced_low = apply_unsharp_masking(original, sigma=1.0, alpha=0.5)
    enhanced_mid = apply_unsharp_masking(original, sigma=1.0, alpha=1.5)
    enhanced_high = apply_unsharp_masking(original, sigma=1.0, alpha=4.0)

    # Visualization
    titles = ['Original', 'Alpha = 0.5 (Subtle)', 'Alpha = 1.5 (Balanced)', 'Alpha = 4.0 (Aggressive)']
    images = [original, enhanced_low, enhanced_mid, enhanced_high]

    plt.figure(figsize=(16, 10))
    for i in range(4):
        plt.subplot(2, 2, i+1)
        plt.imshow(images[i], cmap='gray')
        plt.title(titles[i])
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()

    # Optional: Save the best one for your report
    # cv2.imwrite(str(DATA / "Fracture_Enhanced.png"), enhanced_mid)

from pathlib import Path
DATA = Path(__file__).resolve().parents[2] / "data"

import numpy as np
import cv2
import matplotlib.pyplot as plt

def solve_section_6():
    # Load the image
    path = str(DATA / "Metacarpal_fracture.png")
    I = cv2.imread(path, 0)
    if I is None:
        print("Image not found!")
        return

    # 1. Construct Gaussian Kernel explicitly (5x5, sigma^2 = 1.0 -> sigma = 1.0)
    sigma = 1.0
    size = 5
    kernel_1d = cv2.getGaussianKernel(size, sigma)
    kernel_2d = np.outer(kernel_1d, kernel_1d)

    # 2. Compute B = g * I (Blurred Image)
    # Using filter2D to apply the explicit kernel
    B = cv2.filter2D(I.astype(np.float64), -1, kernel_2d)

    # 3. Compute D = I - B (Detail Image)
    D = I.astype(np.float64) - B

    # Visualization
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(I, cmap='gray')
    plt.title("Original Image (I)")
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.imshow(B, cmap='gray')
    plt.title("Blurred Image (B)")
    plt.axis('off')

    plt.subplot(1, 3, 3)
    # Note: Detail image often looks dark, we add 128 or normalize to see features better
    plt.imshow(D, cmap='gray')
    plt.title("Detail Image (D = I - B)")
    plt.axis('off')

    plt.tight_layout()
    plt.show()

solve_section_6()

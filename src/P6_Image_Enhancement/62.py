from pathlib import Path
DATA = Path(__file__).resolve().parents[2] / "data"

import numpy as np
import cv2
import matplotlib.pyplot as plt


path = str(DATA / "Metacarpal_fracture.png")
I = cv2.imread(path, 0)

if I is None:
    print("Error: Image not found!")
else:
    
    sigma = 1.0
    kernel_1d = cv2.getGaussianKernel(5, sigma)
    kernel_2d = np.outer(kernel_1d, kernel_1d)
    
    B = cv2.filter2D(I.astype(np.float64), -1, kernel_2d)
    D = I.astype(np.float64) - B

    alpha = 1.2

    I_sharp = B + (1.0 + alpha) * D

    I_sharp_final = np.clip(I_sharp, 0, 255).astype(np.uint8)


    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    plt.imshow(I, cmap='gray')
    plt.title("Original Radiograph (I)")
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.imshow(I_sharp_final, cmap='gray')
    plt.title(f"Sharpened Result (alpha={alpha})")
    plt.axis('off')

    plt.tight_layout()
    plt.show()

    # --- Brief Comment on the result ---
    print("\nComment on Fracture Visibility:")
    print("The fracture line is significantly clearer in the sharpened image.")
    print("By amplifying the high-frequency details (D) and adding them back to the base structure,")
    print("the local contrast of the hairline fracture is increased, making it much easier to detect.")

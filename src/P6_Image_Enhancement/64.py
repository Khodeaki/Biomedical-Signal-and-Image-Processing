from pathlib import Path
DATA = Path(__file__).resolve().parents[2] / "data"

import numpy as np
import cv2
import matplotlib.pyplot as plt


path = str(DATA / "Metacarpal_fracture.png")
I = cv2.imread(path, 0).astype(np.float64)

B = cv2.GaussianBlur(I, (5, 5), 1.0)


f = np.array([[1,  0,  1],
              [0,  0,  0],
              [-1, 0, -1]])
E = cv2.filter2D(I, -1, f)


I_edgeboost = B + E
I_edgeboost_final = np.clip(I_edgeboost, 0, 255).astype(np.uint8)


plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(E, cmap='gray')
plt.title("Edge Response (E)")
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(I_edgeboost_final, cmap='gray')
plt.title("Edge Boosted Result")
plt.axis('off')

plt.subplot(1, 3, 3)
unsharp = np.clip(B + 1.2 * (I - B), 0, 255).astype(np.uint8)
plt.imshow(unsharp, cmap='gray')
plt.title("Comparison: Unsharp Masking")
plt.axis('off')

plt.tight_layout()
plt.show()

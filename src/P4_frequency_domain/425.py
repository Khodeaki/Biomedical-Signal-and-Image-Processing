from pathlib import Path
DATA = Path(__file__).resolve().parents[2] / "data"

import numpy as np
import cv2
import matplotlib.pyplot as plt
from scipy import fftpack

# Load the images
image_1 = cv2.imread(str(DATA / "MRI_1.png"), 0)  # Grayscale
image_2 = cv2.imread(str(DATA / "MRI_2.png"), 0)  # Grayscale

# 2D Fourier Transform of the images
f_transform_1 = fftpack.fft2(image_1)
f_transform_2 = fftpack.fft2(image_2)

# Shift zero-frequency components to the center
f_transform_1_shifted = fftpack.fftshift(f_transform_1)
f_transform_2_shifted = fftpack.fftshift(f_transform_2)

# Magnitude and Phase of the Fourier Transforms
magnitude_1 = np.abs(f_transform_1_shifted)
magnitude_2 = np.abs(f_transform_2_shifted)
phase_1 = np.angle(f_transform_1_shifted)
phase_2 = np.angle(f_transform_2_shifted)

# Plot magnitude and phase of both images
plt.figure(figsize=(12, 8))

# Magnitude and Phase of MRI_1
plt.subplot(2, 2, 1)
plt.imshow(np.log(1 + magnitude_1), cmap='gray')
plt.title('Magnitude of MRI_1.png')
plt.colorbar()

plt.subplot(2, 2, 2)
plt.imshow(phase_1, cmap='gray')
plt.title('Phase of MRI_1.png')
plt.colorbar()

# Magnitude and Phase of MRI_2
plt.subplot(2, 2, 3)
plt.imshow(np.log(1 + magnitude_2), cmap='gray')
plt.title('Magnitude of MRI_2.png')
plt.colorbar()

plt.subplot(2, 2, 4)
plt.imshow(phase_2, cmap='gray')
plt.title('Phase of MRI_2.png')
plt.colorbar()

plt.tight_layout()
plt.show()

# Create an image with magnitude of MRI_1 and phase of MRI_2
f_combined_1 = magnitude_1 * np.exp(1j * phase_2)
image_combined_1 = np.abs(fftpack.ifft2(fftpack.ifftshift(f_combined_1)))

# Create an image with magnitude of MRI_2 and phase of MRI_1
f_combined_2 = magnitude_2 * np.exp(1j * phase_1)
image_combined_2 = np.abs(fftpack.ifft2(fftpack.ifftshift(f_combined_2)))

# Plot the images with combined magnitude and phase
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.imshow(image_combined_1, cmap='gray')
plt.title('Magnitude of MRI_1 and Phase of MRI_2')
plt.colorbar()

plt.subplot(1, 2, 2)
plt.imshow(image_combined_2, cmap='gray')
plt.title('Magnitude of MRI_2 and Phase of MRI_1')
plt.colorbar()

plt.tight_layout()
plt.show()

from pathlib import Path
DATA = Path(__file__).resolve().parents[2] / "data"

import numpy as np
import cv2
from scipy import fftpack
import matplotlib.pyplot as plt

def apply_lpf(image, cutoff_frequency=30):
    # Convert image to frequency domain
    f_transform = fftpack.fft2(image)
    f_transform_shifted = fftpack.fftshift(f_transform)
    
    # Create a low-pass filter mask
    rows, cols = image.shape
    crow, ccol = rows // 2, cols // 2
    mask = np.zeros((rows, cols))
    mask[crow - cutoff_frequency:crow + cutoff_frequency, ccol - cutoff_frequency:ccol + cutoff_frequency] = 1
    
    # Apply the mask to the frequency domain
    f_transform_shifted *= mask
    
    # Convert back to the spatial domain
    f_transform_shifted = fftpack.ifftshift(f_transform_shifted)
    img_lpf = np.abs(fftpack.ifft2(f_transform_shifted))
    
    return img_lpf
def apply_hpf(image, cutoff_frequency=30):
    # Convert image to frequency domain
    f_transform = fftpack.fft2(image)
    f_transform_shifted = fftpack.fftshift(f_transform)
    
    # Create a high-pass filter mask
    rows, cols = image.shape
    crow, ccol = rows // 2, cols // 2
    mask = np.ones((rows, cols))
    mask[crow - cutoff_frequency:crow + cutoff_frequency, ccol - cutoff_frequency:ccol + cutoff_frequency] = 0
    
    # Apply the mask to the frequency domain
    f_transform_shifted *= mask
    
    # Convert back to the spatial domain
    f_transform_shifted = fftpack.ifftshift(f_transform_shifted)
    img_hpf = np.abs(fftpack.ifft2(f_transform_shifted))
    
    return img_hpf
# Load the image
image_path = str(DATA / "MRI_1.png")
image = cv2.imread(image_path, 0)  # Load as grayscale

# Apply LPF and HPF
lpf_image = apply_lpf(image, cutoff_frequency=30)
hpf_image = apply_hpf(image, cutoff_frequency=30)

# Display results
plt.figure(figsize=(12, 6))
plt.subplot(1, 3, 1)
plt.imshow(image, cmap='gray')
plt.title("Original Image")
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(lpf_image, cmap='gray')
plt.title("Low Pass Filtered Image")
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(hpf_image, cmap='gray')
plt.title("High Pass Filtered Image")
plt.axis('off')

plt.tight_layout()
plt.show()

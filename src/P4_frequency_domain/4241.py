import numpy as np
import cv2
from scipy import fftpack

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

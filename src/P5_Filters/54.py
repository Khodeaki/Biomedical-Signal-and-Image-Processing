import numpy as np

# 4. Bilateral Filter (Edge-Preserving Smoothing)
def apply_bilateral_filter(image, kernel_size, sigma_s, sigma_r):
    rows, cols = image.shape
    pad = kernel_size // 2
    padded_img = np.pad(image, pad, mode='reflect').astype(float)
    output = np.zeros_like(image, dtype=float)
    
    # Pre-calculate spatial distance weights
    x, y = np.mgrid[-pad:pad+1, -pad:pad+1]
    spatial_kernel = np.exp(-(x**2 + y**2) / (2 * sigma_s**2))

    for i in range(rows):
        for j in range(cols):
            window = padded_img[i:i+kernel_size, j:j+kernel_size]
            
            # Calculate range weights based on intensity difference
            pivot_pixel = padded_img[i+pad, j+pad]
            intensity_diff = window - pivot_pixel
            range_kernel = np.exp(-(intensity_diff**2) / (2 * sigma_r**2))
            
            # Combined weights: Spatial * Range
            bilateral_weight = spatial_kernel * range_kernel
            # Normalize the weights
            bilateral_weight /= np.sum(bilateral_weight)
            
            output[i, j] = np.sum(window * bilateral_weight)
            
    return output.astype(np.uint8)

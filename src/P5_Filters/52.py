import numpy as np

# 2. Gaussian Filter
def get_gaussian_kernel(size, sigma=1.0):
    # Create a 2D Gaussian kernel manually
    kernel = np.fromfunction(
        lambda x, y: (1/(2*np.pi*sigma**2)) * np.exp(-((x-(size//2))**2 + (y-(size//2))**2)/(2*sigma**2)),
        (size, size)
    )
    # Normalize the kernel so sum equals 1
    return kernel / np.sum(kernel)

def apply_gaussian_filter(image, kernel_size=3, sigma=1.0):
    rows, cols = image.shape
    pad = kernel_size // 2
    kernel = get_gaussian_kernel(kernel_size, sigma)
    
    padded_img = np.pad(image, pad, mode='reflect')
    output = np.zeros_like(image, dtype=float)

    for i in range(rows):
        for j in range(cols):
            window = padded_img[i:i+kernel_size, j:j+kernel_size]
            # Perform element-wise multiplication and sum (Convolution)
            output[i, j] = np.sum(window * kernel)
            
    return output.astype(np.uint8)

import numpy as np

# 3. Median Filter
def apply_median_filter(image, kernel_size=3):
    rows, cols = image.shape
    pad = kernel_size // 2
    padded_img = np.pad(image, pad, mode='reflect')
    output = np.zeros_like(image)

    for i in range(rows):
        for j in range(cols):
            window = padded_img[i:i+kernel_size, j:j+kernel_size]
            # Replace center pixel with the median value of neighborhood
            output[i, j] = np.median(window)
            
    return output.astype(np.uint8)

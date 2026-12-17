import numpy as np

# 1. Mean Filter (Box Filter)
def apply_mean_filter(image, kernel_size=3):
    rows, cols = image.shape
    pad = kernel_size // 2
    # Add padding to handle border pixels
    padded_img = np.pad(image, pad, mode='constant', constant_values=0)
    output = np.zeros_like(image)

    for i in range(rows):
        for j in range(cols):
            # Extract the local neighborhood (window)
            window = padded_img[i:i+kernel_size, j:j+kernel_size]
            # Calculate the average value of the window
            output[i, j] = np.mean(window)
            
    return output.astype(np.uint8)

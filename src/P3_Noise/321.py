import numpy as np

def noise(a, L, noise_type):
    if noise_type == "uniform":
        return np.random.uniform(-a, a, L)
    elif noise_type == "normal":
        return np.random.normal(0, a**2, L)
    elif noise_type == "impulse":
        p = 0.05
        noise_vector = np.random.choice([a, -a, 0], size=L, p=[p/2, p/2, 1-p])
        return noise_vector

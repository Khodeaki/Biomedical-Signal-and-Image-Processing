import numpy as np
np.random.seed(42)
import matplotlib.pyplot as plt
import scipy.stats as stats

# --- Noise Function ---
def noise(a, L, noise_type):
    if noise_type == "uniform":
        return np.random.uniform(-a, a, L)
    elif noise_type == "normal":
        return np.random.normal(0, a**2, L)
    elif noise_type == "impulse":
        p = 0.05
        return np.random.choice([a, -a, 0], size=L, p=[p/2, p/2, 1-p])

# --- Parameters ---
L_total = 10000
a = 0.2

# --- Generate Noise Vectors ---
N1 = noise(a, L_total, 'uniform')
N2 = noise(a, L_total, 'normal')

# --- 2. Mean as a function of L ---
L_vals = np.arange(1, 1001)
mean_N1 = [np.mean(N1[:L]) for L in L_vals]
mean_N2 = [np.mean(N2[:L]) for L in L_vals]

# Length of the signal
L = 10000

# Generate the time vector for the signal 
t = np.linspace(0, 2, L)
x_t = np.sin(2 * np.pi * 1 * t)

# Assuming noise vectors N1 and N2 are already generated from the previous code
# Add noise to the signal
x_n1 = x_t + N1[:L]
x_n2 = x_t + N2[:L]

# Energy function definition
def energy(x):
    return np.mean(x**2)

# Example usage
E_x = energy(x_t)  # Energy of original signal
E_n1 = energy(N1)  # Energy of uniform noise
E_n2 = energy(N2)  # Energy of normal noise
# Energy function definition (from previous section)
def energy(x):
    return np.mean(x**2)

# Compute energy of the signals
E_x = energy(x_t)  # Energy of original signal
E_n1 = energy(N1)  # Energy of uniform noise
E_n2 = energy(N2)  # Energy of normal noise
E_xn1 = energy(x_n1)  # Energy of noisy signal xn1
E_xn2 = energy(x_n2)  # Energy of noisy signal xn2

# Print the computed energy values
print(f"Energy of original signal: {E_x}")
print(f"Energy of uniform noise: {E_n1}")
print(f"Energy of normal noise: {E_n2}")
print(f"Energy of noisy signal xn1: {E_xn1}")
print(f"Energy of noisy signal xn2: {E_xn2}")

# Verify the relation Exn = Ex + EN
print(f"Exn1 = Ex + EN1: {np.isclose(E_xn1, E_x + E_n1)}")
print(f"Exn2 = Ex + EN2: {np.isclose(E_xn2, E_x + E_n2)}")

# Check if Ex+y = Ex + Ey
E_x_plus_n1 = energy(x_t + N1[:L])  # Energy of x + N1
E_x_plus_n2 = energy(x_t + N2[:L])  # Energy of x + N2
print(f"Ex + EN1 = Ex + EN1: {np.isclose(E_x_plus_n1, E_x + E_n1)}")
print(f"Ex + EN2 = Ex + EN2: {np.isclose(E_x_plus_n2, E_x + E_n2)}")

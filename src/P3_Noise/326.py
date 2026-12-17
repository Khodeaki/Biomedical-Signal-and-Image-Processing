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

# Compute correct SNR for noisy signals
SNR1 = E_x / E_n1
SNR2 = E_x / E_n2

print(f"SNR for uniform noise: {SNR1}")
print(f"SNR for normal noise: {SNR2}")

# Increase noise level and observe changes
a_values = np.arange(0.1, 2, 0.1)
snr_uniform = []
snr_normal = []

for a_val in a_values:
    N1 = noise(a_val, L, 'uniform')
    N2 = noise(a_val, L, 'normal')
    
    E_signal = energy(x_t)
    E_N1 = energy(N1)
    E_N2 = energy(N2)
    
    snr_uniform.append(E_signal / E_N1)
    snr_normal.append(E_signal / E_N2)

plt.plot(a_values, snr_uniform, label='SNR (Uniform Noise)')
plt.plot(a_values, snr_normal, label='SNR (Normal Noise)')
plt.xlabel('Noise Level (a)')
plt.ylabel('SNR')
plt.legend()
plt.title('SNR vs Noise Level')
plt.grid(True)
plt.show()

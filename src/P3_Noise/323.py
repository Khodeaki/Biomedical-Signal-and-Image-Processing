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

# --- 1. Plot Histograms ---
fig, (ax1, ax2) = plt.subplots(1,2, figsize=(12,5))

# Uniform Noise Histogram
ax1.hist(N1, bins=50, color='skyblue', edgecolor='black', alpha=0.7)
ax1.set_title('Uniform Noise Histogram')
ax1.set_xlabel('Value')
ax1.set_ylabel('Frequency')
ax1.grid(True)

# Normal Noise Histogram
ax2.hist(N2, bins=50, color='salmon', edgecolor='black', alpha=0.7, density=True)
ax2.set_title('Normal Noise Histogram')
ax2.set_xlabel('Value')
ax2.set_ylabel('Probability Density')
ax2.grid(True)

# Fit and plot normal PDF on N2
mu, std = stats.norm.fit(N2)
x = np.linspace(mu - 4*std, mu + 4*std, 200)
pdf = stats.norm.pdf(x, mu, std)
ax2.plot(x, pdf, 'k', linewidth=2, label='Fitted Normal PDF')
ax2.axvline(mu, color='red', linestyle='--', label='Mean')
ax2.legend()

plt.tight_layout()
plt.show()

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

# Plot the original and noisy signals
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.plot(t, x_t, label='Original Signal', color='blue')
plt.title("Original Signal $x(t)$")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(t, x_n1, label='Noisy Signal $x_{n1}(t)$', color='red')
plt.plot(t, x_n2, label='Noisy Signal $x_{n2}(t)$', color='green')
plt.title("Noisy Signals")
plt.legend()

plt.tight_layout()
plt.show()

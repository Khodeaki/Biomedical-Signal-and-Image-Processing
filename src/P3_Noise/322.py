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

plt.figure(figsize=(10,5))
plt.plot(L_vals, mean_N1, label='Mean of N1 (Uniform)')
plt.plot(L_vals, mean_N2, label='Mean of N2 (Normal)')
plt.axhline(0, color='k', linestyle='--', label='Expected Mean')
plt.title('Mean of Noise Vectors vs Sample Size L')
plt.xlabel('Sample Size L')
plt.ylabel('Mean Value')
plt.legend()
plt.grid(True)
plt.show()

# --- 3. Energy as a function of L ---
energy_N1 = [np.mean(N1[:L]**2) for L in L_vals]
energy_N2 = [np.mean(N2[:L]**2) for L in L_vals]

plt.figure(figsize=(10,5))
plt.plot(L_vals, energy_N1, label='Energy of N1 (Uniform)')
plt.plot(L_vals, energy_N2, label='Energy of N2 (Normal)')
plt.title('Energy of Noise Vectors vs Sample Size L')
plt.xlabel('Sample Size L')
plt.ylabel('Energy Value')
plt.legend()
plt.grid(True)
plt.show()

# --- 4. Cross-Correlation vs L ---
cross_corr = [np.mean(N1[:L]*N2[:L]) for L in L_vals]

plt.figure(figsize=(10,5))
plt.plot(L_vals, cross_corr)
plt.title('Cross-Correlation of N1 and N2 vs Sample Size L')
plt.xlabel('Sample Size L')
plt.ylabel('Cross-Correlation c12')
plt.axhline(0, color='k', linestyle='--', label='Expected Value for Independent Noise')
plt.legend()
plt.grid(True)
plt.show()

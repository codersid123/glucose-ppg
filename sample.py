import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
from scipy.signal import welch, butter, lfilter, correlate
np.random.seed(42)

lam = 2.0
num_events = 1000

# Generate inter-arrival times (Exponential)
inter_arrival_times = np.random.exponential(1/lam, num_events)

# Arrival times are cumulative sums of inter-arrival times
arrival_times = np.cumsum(inter_arrival_times)
# N(t) is the count
counts = np.arange(1, num_events + 1)

# Ensemble estimation for Mean and Variance of N(t) at specific time T
T_target = 10.0
num_trials = 5000
counts_at_T = []

for _ in range(num_trials):
    t_sum = 0
    c = 0
    while t_sum < T_target:
        t_sum += np.random.exponential(1/lam)
        if t_sum < T_target:
            c += 1
    counts_at_T.append(c)

empirical_mean_Nt = np.mean(counts_at_T)
empirical_var_Nt = np.var(counts_at_T)

print(f"At t = {T_target}, Lambda = {lam}")
print(f"Theoretical E[N(t)]   = {lam * T_target:.4f} | Empirical = {empirical_mean_Nt:.4f}")
print(f"Theoretical Var(N(t)) = {lam * T_target:.4f} | Empirical = {empirical_var_Nt:.4f}")

# Plotting
fig, axs = plt.subplots(1, 2, figsize=(15, 4))

# Plot 1: Poisson Counting Process (first 50 events for visibility)
axs[0].step(np.insert(arrival_times[:50], 0, 0), np.insert(counts[:50], 0, 0), where='post', color='b')
axs[0].set_title('Poisson Process N(t)')
axs[0].set_xlabel('Time (t)')
axs[0].set_ylabel('Number of Arrivals N(t)')
axs[0].grid(True)

# Plot 2: Inter-arrival times PDF verification
bins = np.linspace(0, max(inter_arrival_times), 50)
axs[1].hist(inter_arrival_times, bins=bins, density=True, alpha=0.6, color='y')
axs[1].plot(bins, lam * np.exp(-lam * bins), 'r-', lw=2)
axs[1].set_title('Inter-arrival Times Distribution')
axs[1].set_xlabel('Time')

plt.tight_layout()
plt.show()
    
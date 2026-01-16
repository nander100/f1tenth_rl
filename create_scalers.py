# import numpy as np

# # Load your new CSV with 320 features
# data = np.loadtxt('/sim_ws/src/ground_truth/raw_data/optimized_trace_with_speed/spielberg_0m_150e_speed_lidar_history.csv', delimiter=',')

# X = data[:, :-3]  # 320 features
# y = data[:, -3:]  # speed, dx, dy

# # Compute new scalers
# X_mean = X.mean(axis=0)
# X_std = X.std(axis=0) + 1e-8
# y_mean = y.mean(axis=0)
# y_std = y.std(axis=0) + 1e-8

# # Save new scalers
# np.savez('/sim_ws/src/ground_truth/raw_data/scalers_320d.npz',
#          X_mean=X_mean, X_std=X_std, y_mean=y_mean, y_std=y_std)

# print(f"Saved scalers: X shape {X_mean.shape}, y shape {y_mean.shape}")

import numpy as np

data = np.loadtxt('/sim_ws/src/ground_truth/raw_data/optimized_trace_lookahead_2/dagger_spielberg_100m_0e_forward.csv', delimiter=',')

X = data[:, :-2]      # 64 lidar features
y = data[:,-2:]    # last 2 values are dx and dy

X_mean = X.mean(axis=0)
X_std = X.std(axis=0) + 1e-8
y_mean = y.mean(axis=0)  # Shape: (2,)
y_std = y.std(axis=0) + 1e-8  # Shape: (2,)

np.savez('/sim_ws/src/ground_truth/raw_data/scalers_64D.npz',
         X_mean=X_mean, X_std=X_std, y_mean=y_mean, y_std=y_std)

print(f"Saved: X_mean shape {X_mean.shape}, y_mean shape {y_mean.shape}")
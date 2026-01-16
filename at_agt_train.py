import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np

# --------------------------
# Dataset Class
# --------------------------
class LidarCorrectionDataset(Dataset):
    def __init__(self, csv_file):
        # Load CSV: each row = [320 lidar features, speed, dx, dy]
        data = np.loadtxt(csv_file, delimiter=',')
        X = data[:, :-3]  # lidar features
        y = data[:, -3:-1]  # dx, dy ,speed #cutting off speed for now

        # Compute mean and std
        self.X_mean = X.mean(axis=0)
        self.X_std = X.std(axis=0) + 1e-8
        self.y_mean = y.mean(axis=0)
        self.y_std = y.std(axis=0) + 1e-8

        # Normalize
        X_norm = (X - self.X_mean) / self.X_std
        y_norm = (y - self.y_mean) / self.y_std

        # Convert to tensors
        self.X = torch.tensor(X_norm, dtype=torch.float32)
        self.y = torch.tensor(y_norm, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class LidarCorrectionModel(nn.Module):
    def __init__(self, input_dim=64, output_dim=2):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 512),    # 0
            nn.ReLU(),                   # 1
            nn.BatchNorm1d(512),         # 2
            nn.ReLU(),                   # 3
            nn.Linear(512, 128),         # 4
            nn.ReLU(),                   # 5
            nn.BatchNorm1d(128),         # 6
            nn.ReLU(),                   # 7
            nn.Linear(128, 64),          # 8
            nn.ReLU(),                   # 9
            nn.BatchNorm1d(64),          # 10
            nn.ReLU(),                   # 11
            nn.Linear(64, 32),           # 12
            nn.ReLU(),                   # 13
            nn.Linear(32, output_dim)    # 14
        )
    
    def forward(self, x):
        return self.network(x)
# --------------------------
# Training Function
# --------------------------
def train_model(csv_file, epochs=300, batch_size=64, lr=1e-3, device='cpu'):
    # Load dataset
    dataset = LidarCorrectionDataset(csv_file)
    np.savez("scalers.npz",
         X_mean=dataset.X_mean,
         X_std=dataset.X_std,
         y_mean=dataset.y_mean,
         y_std=dataset.y_std)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Initialize model
    model = LidarCorrectionModel()
    model.to(device)

    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Training loop
    for epoch in range(epochs):
        epoch_loss = 0.0
        for X_batch, y_batch in dataloader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * X_batch.size(0)

        avg_loss = epoch_loss / len(dataset)
        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {avg_loss:.6f}")

    # Save model
    torch.save(model.state_dict(), "spielberg_150m_50e_speed_lidar_history.pth")
    print("Training complete. Model saved to spielberg_150m_50e_speed_lidar_history.pth")
    return model

# --------------------------
# Run Training
# --------------------------
if __name__ == "__main__":
    csv_file = "/sim_ws/src/ground_truth/raw_data/optimized_trace_with_speed/spielberg_150m_50e_speed_lidar_history.csv"  # replace with your dataset path
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = train_model(csv_file, epochs=300, batch_size=64, lr=1e-3, device=device)

import pandas as pd
import torch

# Load Data
data = pd.read_csv("data/2023_nba_player_stats.csv")

# Create Win% column
data["Win%"] = data["W"] / (data["W"] + data["L"])

# Weights for player_score variable
weights = {
    'PTS': 0.3,
    'REB': 0.15,
    'AST': 0.15,
    'STL': 0.1,
    'BLK': 0.1,
    'FG%': 0.1,
    '3P%': 0.05,
    'FT%': 0.05,
    'DD2': 0.1,
    'TD3': 0.15,
    'Win%': 0.1,
    'TOV': -0.2,
    'PF': -0.05
}

# Normalize stats (0-1)
for col in weights.keys():
    if col in data.columns:
        data[col + "_norm"] = (data[col] - data[col].min()) / (data[col].max() - data[col].min())
    else:
        print(f"Warning: {col} not found in dataset.")

# Compute player_score
data["player_score"] = 0
for col, weight in weights.items():
    if col + "_norm" in data.columns:
        data["player_score"] += data[col + "_norm"] * weight

# One-hot encode POS and Team
pos_dummies = pd.get_dummies(data["POS"], prefix="POS")
team_dummies = pd.get_dummies(data["Team"], prefix="Team")

# Combine numeric features (Age) with one-hot encoded features
X_features = pd.concat([data["Age"], pos_dummies, team_dummies], axis=1)
y_target = data["player_score"]

# Convert to tensors
X_tensor = torch.tensor(X_features.fillna(0).astype(float).to_numpy(), dtype=torch.float32)
y_tensor = torch.tensor(y_target.fillna(0).astype(float).to_numpy(), dtype=torch.float32).unsqueeze(1)

print("X shape:", X_tensor.shape)
print("y shape:", y_tensor.shape)

# Save tensors
torch.save((X_tensor, y_tensor), "processed_data.pt")
print("Saved processed_data.pt with X and y tensors")
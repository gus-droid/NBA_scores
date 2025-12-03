import pandas as pd
import torch

# Load Data + Create points per game
data = pd.read_csv("data/2023_nba_player_stats.csv")
data["PPG"] = data["PTS"] / data["GP"]

# Create binary target: 1 if player scored more than 20 PPG
data["PTS_above_20"] = (data["PPG"] > 20).astype(int)

features = [
    "Age", 
    "Min",
    "FGM",
    "FGA",
    "FG%",
    "3PM",
    "3PA",
    "3P%",
    "FTM",
    "FTA",
    "FT%",
    "REB",
    "AST",
    "STL",
    "BLK",
    "TOV",
    "PF"
]

# normalize features
X_numeric = data[features].fillna(0)
X_numeric = (X_numeric - X_numeric.min()) / (X_numeric.max() - X_numeric.min())

# convert categorical values to numerical ones
pos_dummies = pd.get_dummies(data["POS"], prefix="POS")
team_dummies = pd.get_dummies(data["Team"], prefix="Team")

# Final Features + y
X_features = pd.concat([X_numeric, pos_dummies, team_dummies], axis=1)
X_features = X_features.astype('float32')
y_target = data["PTS_above_20"].astype("float32")
X_features.to_csv("processed_X_columns.csv", index=False)

# Convert to tensors
X_tensor = torch.tensor(X_features.values, dtype=torch.float32)
y_tensor = torch.tensor(y_target.values, dtype=torch.float32).unsqueeze(1)

print("X shape:", X_tensor.shape)
print("y shape:", y_tensor.shape)

# Save tensors
torch.save((X_tensor, y_tensor), "processed_data.pt")
print("Saved processed_data.pt with X and y tensors")
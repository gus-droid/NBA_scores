import torch
import pandas as pd
from model import NeuralNetwork

# Load processed columns
columns = pd.read_csv("processed_X_columns.csv").columns.tolist()

# Load the model
model = NeuralNetwork(len(columns))
model.load_state_dict(torch.load("nba_model.pt", map_location="cpu"))
model.eval()

# Load full original dataset
data = pd.read_csv("data/2023_nba_player_stats.csv")

# Compute PPG to display for user
data["PPG"] = data["PTS"] / data["GP"]

# NORMALIZE THE NUMERIC FEATURES (must match data.py exactly!)
numeric_features = [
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
data_numeric = data[numeric_features].fillna(0)
data_numeric_normalized = (data_numeric - data_numeric.min()) / (data_numeric.max() - data_numeric.min())

# Ask for a player
player_name = input("Enter player name: ")

# Locate player
player_row = data[data["PName"].str.lower() == player_name.lower()]

if player_row.empty:
    print("Player not found in dataset.")
    exit()

player_idx = player_row.index[0]
player_row = player_row.iloc[0]

# Build dictionary with all-zero features
player_data = {col: 0 for col in columns}

# Fill NORMALIZED numeric features
for feature in numeric_features:
    if feature in columns:
        player_data[feature] = data_numeric_normalized.loc[player_idx, feature]

# Fill one-hot POS
pos_col = f"POS_{player_row['POS']}"
if pos_col in columns:
    player_data[pos_col] = 1

# Fill one-hot TEAM
team_col = f"Team_{player_row['Team']}"
if team_col in columns:
    player_data[team_col] = 1

# Create input vector
X_player = torch.tensor([[player_data[c] for c in columns]], dtype=torch.float32)

# Predict
with torch.no_grad():
    prob = model(X_player).item()

print("\n==========================")
print(f"Player: {player_name}")
print(f"Actual PPG: {player_row['PPG']:.1f}")
print(f"Predicted probability of >20 PPG = {prob:.3f}")
print("==========================")
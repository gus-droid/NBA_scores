import torch
import pandas as pd
from model import NeuralNetwork

# Load and set model to evaluation mode
model = NeuralNetwork()
model.load_state_dict(torch.load("nba_model.pt"))
model.eval()

# Example: create a single player input
player_data = {
    'Age': 30,
    'POS_C': 1, 'POS_F': 0, 'POS_G': 0, 'POS_PF': 0, 'POS_PG': 0, 'POS_SF': 0, 'POS_SG': 0,
    'Team_ATL': 0, 'Team_BKN': 0, 'Team_BOS': 0, 'Team_CHA': 0, 'Team_CHI': 0, 'Team_CLE': 0,
    'Team_DAL': 0, 'Team_DEN': 1, 'Team_DET': 0, 'Team_GSW': 0, 'Team_HOU': 0, 'Team_IND': 0,
    'Team_LAC': 0, 'Team_LAL': 0, 'Team_MEM': 0, 'Team_MIA': 0, 'Team_MIL': 0, 'Team_MIN': 0,
    'Team_NOP': 0, 'Team_NYK': 0, 'Team_OKC': 0, 'Team_ORL': 0, 'Team_PHI': 0, 'Team_PHX': 0,
    'Team_POR': 0, 'Team_SAC': 0, 'Team_SAS': 0, 'Team_TOR': 0, 'Team_UTA': 0, 'Team_WAS': 0
}

# Convert to tensor
X_player = torch.tensor([list(player_data.values())], dtype=torch.float32)

# Predict player_score
with torch.no_grad():
    score = model(X_player)

print(f"Predicted player score: {score.item():.4f}")

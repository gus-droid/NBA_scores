# NBA Player Performance Predictor

Predicts a player's overall performance score (`player_score`) based on **age, position, and team**. The model uses a simple neural network trained on 2023 NBA statistics to estimate how good a player is likely to perform.

---

## Data

- Source: `[2023_nba_player_stats.csv`](https://www.kaggle.com/datasets/amirhosseinmirzaie/nba-players-stats2023-season)  
- Includes columns such as points, rebounds, assists, steals, blocks, shooting percentages, double-doubles, triple-doubles, turnovers, personal fouls, wins/losses, and more.  
- Preprocessing:
  - Normalized numeric stats (0–1)  
  - One-hot encoded position and team  
  - Computed `player_score` as a weighted sum of key stats  

---

## Model

- **Architecture:** Feedforward neural network
- **Input:** 38 features (Age + one-hot encoded position + one-hot encoded team)
- **Hidden layers:**
  - Linear(38 → 32) → ReLU  
  - Linear(32 → 16) → ReLU  
- **Output:** Linear(16 → 1) → predicts `player_score`

- **Loss function:** Mean Squared Error (MSE)
- **Optimizer:** Adam
- **Training:** 10 epochs, learning rate 1e-4

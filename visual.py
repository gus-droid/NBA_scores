import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from model import NeuralNetwork
import numpy as np

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

# Load data
data = pd.read_csv("data/2023_nba_player_stats.csv")
data["PPG"] = data["PTS"] / data["GP"]
data["PTS_above_20"] = (data["PPG"] > 20).astype(int)

# Load processed columns and model
columns = pd.read_csv("processed_X_columns.csv").columns.tolist()
model = NeuralNetwork(len(columns))
model.load_state_dict(torch.load("nba_model.pt", map_location="cpu"))
model.eval()

# Normalize features (same as data.py)
numeric_features = [
    "Age", "Min", "FGM", "FGA", "FG%", "3PM", "3PA", "3P%",
    "FTM", "FTA", "FT%", "REB", "AST", "STL", "BLK", "TOV", "PF"
]
data_numeric = data[numeric_features].fillna(0)
data_numeric_normalized = (data_numeric - data_numeric.min()) / (data_numeric.max() - data_numeric.min())

# Get predictions for all players
predictions = []
for idx in range(len(data)):
    player_data = {col: 0 for col in columns}
    
    # Fill numeric features
    for feature in numeric_features:
        if feature in columns:
            player_data[feature] = data_numeric_normalized.iloc[idx][feature]
    
    # Fill POS
    pos_col = f"POS_{data.iloc[idx]['POS']}"
    if pos_col in columns:
        player_data[pos_col] = 1
    
    # Fill Team
    team_col = f"Team_{data.iloc[idx]['Team']}"
    if team_col in columns:
        player_data[team_col] = 1
    
    X_player = torch.tensor([[player_data[c] for c in columns]], dtype=torch.float32)
    
    with torch.no_grad():
        prob = model(X_player).item()
    predictions.append(prob)

data['Predicted_Prob'] = predictions

# Create visualizations
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. Actual PPG vs Predicted Probability
ax1 = axes[0, 0]
colors = ['red' if x == 1 else 'blue' for x in data['PTS_above_20']]
ax1.scatter(data['PPG'], data['Predicted_Prob'], alpha=0.6, c=colors)
ax1.axhline(y=0.5, color='black', linestyle='--', label='0.5 threshold')
ax1.axvline(x=20, color='green', linestyle='--', label='20 PPG threshold')
ax1.set_xlabel('Actual PPG', fontsize=12)
ax1.set_ylabel('Predicted Probability of >20 PPG', fontsize=12)
ax1.set_title('Predicted Probability vs Actual PPG', fontsize=14, fontweight='bold')
ax1.legend(['0.5 threshold', '20 PPG threshold', '>20 PPG', '≤20 PPG'])
ax1.grid(True, alpha=0.3)

# 2. Confusion Matrix
ax2 = axes[0, 1]
predicted_class = (data['Predicted_Prob'] > 0.5).astype(int)
actual_class = data['PTS_above_20']

tn = ((predicted_class == 0) & (actual_class == 0)).sum()
fp = ((predicted_class == 1) & (actual_class == 0)).sum()
fn = ((predicted_class == 0) & (actual_class == 1)).sum()
tp = ((predicted_class == 1) & (actual_class == 1)).sum()

confusion_matrix = np.array([[tn, fp], [fn, tp]])
sns.heatmap(confusion_matrix, annot=True, fmt='d', cmap='Blues', ax=ax2, 
            xticklabels=['≤20 PPG', '>20 PPG'], yticklabels=['≤20 PPG', '>20 PPG'])
ax2.set_xlabel('Predicted', fontsize=12)
ax2.set_ylabel('Actual', fontsize=12)
ax2.set_title('Confusion Matrix', fontsize=14, fontweight='bold')

accuracy = (tp + tn) / (tp + tn + fp + fn)
ax2.text(0.5, -0.15, f'Accuracy: {accuracy:.2%}', 
         ha='center', va='top', transform=ax2.transAxes, fontsize=11)

# 3. Top 20 players by predicted probability
ax3 = axes[1, 0]
top_20 = data.nlargest(20, 'Predicted_Prob')[['PName', 'Predicted_Prob', 'PPG']].sort_values('Predicted_Prob')
colors_top = ['green' if ppg > 20 else 'orange' for ppg in top_20['PPG']]
ax3.barh(range(len(top_20)), top_20['Predicted_Prob'], color=colors_top, alpha=0.7)
ax3.set_yticks(range(len(top_20)))
ax3.set_yticklabels([f"{name} ({ppg:.1f})" for name, ppg in zip(top_20['PName'], top_20['PPG'])], fontsize=9)
ax3.set_xlabel('Predicted Probability', fontsize=12)
ax3.set_title('Top 20 Players by Predicted Probability\n(Green = Actually >20 PPG)', 
              fontsize=14, fontweight='bold')
ax3.axvline(x=0.5, color='red', linestyle='--', alpha=0.5)
ax3.grid(True, alpha=0.3, axis='x')

# 4. Distribution of predictions by actual class
ax4 = axes[1, 1]
above_20 = data[data['PTS_above_20'] == 1]['Predicted_Prob']
below_20 = data[data['PTS_above_20'] == 0]['Predicted_Prob']

ax4.hist(below_20, bins=30, alpha=0.6, label='≤20 PPG (actual)', color='blue', edgecolor='black')
ax4.hist(above_20, bins=30, alpha=0.6, label='>20 PPG (actual)', color='red', edgecolor='black')
ax4.axvline(x=0.5, color='green', linestyle='--', linewidth=2, label='0.5 threshold')
ax4.set_xlabel('Predicted Probability', fontsize=12)
ax4.set_ylabel('Number of Players', fontsize=12)
ax4.set_title('Distribution of Predictions by Actual Class', fontsize=14, fontweight='bold')
ax4.legend()
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('nba_model_visualizations.png', dpi=300, bbox_inches='tight')
print("✅ Saved visualization as 'nba_model_visualizations.png'")
plt.show()

# Print some interesting stats
print("\n" + "="*60)
print("MODEL PERFORMANCE SUMMARY")
print("="*60)
print(f"Total Players: {len(data)}")
print(f"Players with >20 PPG: {actual_class.sum()} ({actual_class.sum()/len(data)*100:.1f}%)")
print(f"Overall Accuracy: {accuracy:.2%}")
print(f"True Positives: {tp} | False Positives: {fp}")
print(f"True Negatives: {tn} | False Negatives: {fn}")

if tp + fp > 0:
    precision = tp / (tp + fp)
    print(f"Precision: {precision:.2%}")
if tp + fn > 0:
    recall = tp / (tp + fn)
    print(f"Recall: {recall:.2%}")

print("\n" + "="*60)
print("MOST CONFIDENT PREDICTIONS")
print("="*60)
print("\nTop 5 predicted to score >20 PPG:")
top_5 = data.nlargest(5, 'Predicted_Prob')[['PName', 'PPG', 'Predicted_Prob']]
for idx, row in top_5.iterrows():
    print(f"  {row['PName']:20s} - Actual: {row['PPG']:5.1f} PPG | Predicted: {row['Predicted_Prob']:.3f}")

print("\nTop 5 predicted to score ≤20 PPG:")
bottom_5 = data.nsmallest(5, 'Predicted_Prob')[['PName', 'PPG', 'Predicted_Prob']]
for idx, row in bottom_5.iterrows():
    print(f"  {row['PName']:20s} - Actual: {row['PPG']:5.1f} PPG | Predicted: {row['Predicted_Prob']:.3f}")

print("\n" + "="*60)
print("BIGGEST MISTAKES")
print("="*60)
data['Error'] = abs(data['PTS_above_20'] - data['Predicted_Prob'])
biggest_errors = data.nlargest(5, 'Error')[['PName', 'PPG', 'Predicted_Prob', 'PTS_above_20']]
for idx, row in biggest_errors.iterrows():
    actual_label = ">20 PPG" if row['PTS_above_20'] == 1 else "≤20 PPG"
    print(f"  {row['PName']:20s} - Actual: {row['PPG']:5.1f} PPG ({actual_label}) | Predicted: {row['Predicted_Prob']:.3f}")
print("="*60)
# NBA Points Per Game Predictor 🏀

A neural network that predicts whether an NBA player will score more than 20 points per game based on their performance statistics.

---

## Introduction

This project builds a binary classifier to predict whether NBA players will average more than 20 PPG—a common benchmark for elite scorers. The model uses a feedforward neural network trained on 2023 NBA statistics, deliberately excluding direct scoring metrics (like total points) to make meaningful predictions based on shot efficiency, playing time, and overall impact statistics.

**Key Objectives:**
- Predict 20+ PPG scorers with >85% accuracy
- Identify which statistics best indicate scoring ability
- Build an interpretable, user-friendly prediction tool

**Why This Matters:** This demonstrates how machine learning can be used to predict everyday outcomes such as the points a player will score in a basketball game. Could also be used for betting on players over/unders on points.

---

## Methods and Results

### Dataset
- **Source**: 2023 NBA season statistics (539 players)
- **Features**: 17 numerical stats + position and team encodings (~60 total features)
  - Shooting: FGM, FGA, FG%, 3PM, 3PA, 3P%, FTM, FTA, FT%
  - Impact: Minutes, rebounds, assists, steals, blocks, turnovers, fouls
  - Demographics: Age, position, team
- **Target**: Binary classification (>20 PPG = 1, ≤20 PPG = 0)

### Model Architecture

```
Input (60+ features)
    ↓
Dense Layer (32 neurons) + ReLU
    ↓
Dense Layer (16 neurons) + ReLU
    ↓
Output (1 neuron) + Sigmoid
    ↓
Probability [0, 1]
```

**Training Details:**
- Loss: Binary Cross-Entropy
- Optimizer: Adam (lr=0.001)
- Epochs: 50 | Batch Size: 32
- Split: 80/20 train/test

### Data Preprocessing
1. **Normalization**: Min-max scaling on all numerical features → [0, 1]
2. **Encoding**: Converted all the Categorical Data such as teams into numerical representation
3. **Feature Engineering**: Calculate PPG, create binary target

### Results

**Performance:**
- **Accuracy**: 93% on test set

**Confusion Matrix:**
```
                Predicted
              ≤20 PPG  >20 PPG
Actual ≤20      484       0
       >20       9      46
```

**Sample Predictions:**

| Player | Actual PPG | Predicted Probability |
|--------|-----------|----------------------|
| Luka Dončić | 32.4 | 0.974 ✅ |
| LeBron James | 28.9 | 0.953 ✅ |
| Joel Embiid | 33.1 | 0.987 ✅ |
| Naz Reid | 11.5 | 0.223 ✅ |
| Anthony Lamb | 6.7 | 0.000 ✅ |

### Visualizations

![Model Performance](nba_model_visualizations.png)

The visualization shows:
1. **Scatter Plot**: Strong correlation between actual PPG and predicted probability
2. **Confusion Matrix**: Low false positive/negative rates
3. **Top 20 Players**: Model correctly identifies elite scorers
4. **Distribution**: Clear separation between classes

---

## Discussion

The biggest challenge I faced was not studying my data carefully enough at the start. I initially trained the model on total points instead of points per game without realizing the difference, which meant the model was trying to predict if players scored more than 20 total points in a season, which basically everyone does. So every time I ran the model it just predicted 1.0 for any player on their likelihood of scoring more than 20 PPG. It took me a while to figure out what was wrong, but once I realized the issue and calculated PPG properly by dividing total points by games played, everything started working. This taught me the importance of really understanding your data and the specific features you're working with before jumping into model training.

Also, the feature engineering process was really valuable and taught me that feature engineering matters a lot. The dataset didn't originally have a PPG column, just total points and games played, so I couldn't solve my problem initially since there was no PPG variable in my dataset. But there was minutes played and total points which allowed me to make a PPG feature by dividing them. This made me think more carefully about what features would actually be useful for prediction. I also learned that including the right features matters way more than having a complex model architecture. Adding minutes played, field goal attempts, and free throw attempts made a huge difference in prediction quality because they capture scoring volume and opportunities, and domain knowledge about basketball like knowing that players who play more minutes have more chances to score helped guide these decisions.

For what this project could look like in the future, I'd like to expand the model to be bale to predict other features as well such as rebounds per game, assists per game, etc. Additionally, I'd like to present this model in a nicer way perhaps through a website using Flask. Additionally, I'd like to see if other models perform better than the Neural Network.

---

## Reproducibility Guide

### Setup
```bash
# Clone repository
git clone https://github.com/yourusername/nba-ppg-predictor.git
cd nba-ppg-predictor

# Install dependencies
pip install torch pandas scikit-learn matplotlib seaborn
```

### Usage
```bash
# 1. Preprocess data
python data.py

# 2. Train model
python train.py

# 3. Make predictions
python main.py
# Enter player name: Luka Doncic

# 4. Generate visualizations
python visualize.py
```

### Project Structure
```
├── data/
│   └── 2023_nba_player_stats.csv    # Raw dataset
├── data.py                           # Preprocessing
├── model.py                          # Neural network
├── train.py                          # Training loop
├── main.py                           # Inference
├── visualize.py                      # Visualizations
└── README.md
```

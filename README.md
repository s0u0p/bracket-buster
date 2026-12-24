# Bracket Buster: Predicting NCAA Men's Tournament Games

Machine learning models that predict NCAA men's tournament game winners from regular-season statistics and pre-tournament computer rankings. They also flag likely upsets before the games are played.

Built for CIS 468 (Data Mining) at Towson University, Fall 2026, by **Gabriel Rawson** and **Claudia dela Paz**.

![Tuned model comparison](figures/final_model_comparison.png)

## Results

All models train on the 2003–2020 tournaments and are scored on the **2021–2025 tournaments (334 games)**, which they never saw during training or tuning.

| Model (tuned, with rankings) | Accuracy | Log loss | Upset recall @ 50% |
|---|---|---|---|
| Baseline: better seed wins | 69.5% | 0.735 | 0% |
| **Gradient boosting** | **73.1%** | **0.579** | 18.0% |
| Random forest | 71.6% | 0.591 | 15.7% |
| Decision tree | 70.4% | 0.616 | 16.9% |
| Logistic regression | 68.3% | 0.598 | 11.2% |
| Naive Bayes | 68.0% | 1.054 | 14.6% |
| Neural network (MLP) | 63.5% | 0.621 | 24.7% |

- **Gradient boosting performed best.** It beat the seed baseline by 3.6 points of accuracy and cut log loss by 21%, so its win probabilities are much better calibrated than "the higher seed wins."
- **Upset alerts:** when the underdog's predicted win chance is at least 20%, the model raises an alert. On the test set it caught **71 of 89 real upsets (80%)**, though only 1 in 3 alerts was an actual upset. The 20% threshold was picked on training seasons only.
- **Expert rankings helped most for the tree-based models.** Adding KenPom, Moore and Whitlock rankings raised the decision tree from 66.2% to 70.4% and the random forest from 68.6% to 70.4% (untuned settings).
- **Some upsets can't be predicted from the data.** The model gave 16-seed Fairleigh Dickinson a 9% chance against 1-seed Purdue in 2023.

![Upset alert thresholds](figures/upset_alert_thresholds.png)

## Method

1. **Data:** Kaggle's [March Machine Learning Mania 2026](https://www.kaggle.com/competitions/march-machine-learning-mania-2026) men's data, 2003–2025. That covers 124,529 regular-season games and 1,449 tournament games.
2. **Team features:** each team's season is summarized in tempo-free stats: offensive, defensive and net efficiency (points per 100 possessions), tempo, margin, win percentage, Dean Oliver's Four Factors for offense and defense, 3-point rate, and seed.
3. **Matchup features:** each tournament game becomes one row of *Team 1 minus Team 2* differences, with Team 1 as the lower team ID, so the label isn't tied to who won.
4. **Rankings:** each team's last Massey Ordinals ranking on or before Selection Sunday (day 133) from KenPom, Moore and Whitlock, plus their average. Using nothing published after that day keeps tournament results out of the features.
5. **Models:** logistic regression, decision tree, random forest, Gaussian Naive Bayes, a multilayer perceptron, and histogram gradient boosting (scikit-learn).
6. **Validation:** forward-chaining cross-validation by season. To tune for 2017, a model trains only on 2003–2016, and so on for validation seasons 2015–2019. Grid search minimizes log loss. The 2021–2025 test set is used only once, for the final scores.
7. **Upsets:** an upset is any game the worse seed wins. Instead of training a separate upset classifier, the models predict every game, and the underdog's predicted win probability drives the alerts.

## Repo layout

```
bracket_buster.ipynb   full analysis: features, EDA, models, tuning, upset alerts
figures/               charts the notebook generates
data/                  Kaggle CSVs go here (not committed)
requirements.txt
```

## Running it

1. Download the competition data from Kaggle (you need a Kaggle account and must accept the competition rules).
2. Put these files in `data/`:
   - `MRegularSeasonDetailedResults.csv`
   - `MNCAATourneyCompactResults.csv`
   - `MNCAATourneySeeds.csv`
   - `MTeams.csv`
   - `MMasseyOrdinals.csv`
3. Install and run:

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook bracket_buster.ipynb
```

Python 3.9 or newer is required.

The last cell has an `ask_model(season, team_a, team_b)` helper that shows what the model would have predicted for any past tournament game, using only earlier seasons for training:

```python
ask_model(2018, "UMBC", "Virginia")
# 2018 R64: (16) UMBC vs (1) Virginia
#   UMBC 7%  |  Virginia 93%
#   Actual winner: UMBC
```

## Limitations

- The test set has only 334 games, so differences of a point or two between models are within noise.
- Features are full-season averages. They don't capture injuries, late-season form or matchup styles.
- The 20% alert threshold favors catching upsets over precision. Raising it gives fewer but more reliable alerts (see the threshold chart).

## Data

The data comes from Kaggle's March Machine Learning Mania 2026 competition and is not redistributed here. Use is subject to the competition's rules.

# NBA Fantasy Stats Predictor

A machine learning project that predicts NBA player fantasy stats for upcoming games. The model predicts **points, rebounds, assists, steals, blocks, and turnovers** using historical player stats, matchup info, and opponent defensive strength.  

This project uses the **NBA API**, **pandas**, and **scikit-learn** to gather data, preprocess it, train a model, and evaluate its performance.  

---

## Project Overview

The project workflow consists of four main scripts:

1. **`fetch_team_defense_and_players.py`**  
   - Loads team defensive ratings from CSV.  
   - Classifies opponents into tiers: `top10`, `mid`, `bottom10`.  
   - Fetches game logs for all active NBA players using `nba_api`.  
   - Aggregates stats by defense tier and location (home/away).  
   - Outputs a JSON file: `nba_player_stats_by_defense.json`.  

2. **`process_player_json_to_csv.py`**  
   - Converts the JSON from the previous script into a CSV (`processed_player_stats.csv`).  
   - Creates consistent columns for each defense tier and home/away combination.  
   - Fills missing stats with zeros to ensure a clean dataset for model training.  

3. **`build_training_dataset.py`**  
   - Loads the processed player stats CSV.  
   - Pulls individual game logs for each player from the 2023-24 season.  
   - Combines features with actual game stats (points, rebounds, assists, steals, blocks, turnovers).  
   - Assigns the opponent’s defense tier and home/away info.  
   - Saves the final training dataset CSV (`training_dataset.csv`) used for modeling.  

4. **`train_nba_fantasy_model.py`**  
   - Loads the training dataset.  
   - One-hot encodes categorical variables (e.g., `home_away`).  
   - Splits data into training and test sets.  
   - Trains a **Random Forest MultiOutputRegressor** to predict all fantasy stats simultaneously.  
   - Evaluates the model using **Mean Absolute Error (MAE)** for each stat.  
   - Saves the trained model to `nba_fantasy_model.joblib` and the feature column order to `feature_columns.json`.  

---

## Usage

I used this in my fantasy predictor project.

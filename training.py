import pandas as pd
import time
from nba_api.stats.static import players
from nba_api.stats.endpoints import playergamelog

# === Define defense tiers (use your real team abbreviations here) ===
top10 = ['BOS', 'MIL', 'MIA', 'DEN', 'PHI', 'GSW', 'MEM', 'UTA', 'MIN', 'CLE']
mid = ['NYK', 'LAC', 'DAL', 'CHA', 'ATL', 'SAC', 'TOR', 'IND', 'ORL', 'DET']
bottom10 = ['DET', 'HOU', 'WAS', 'POR', 'NOP', 'SAS', 'OKC', 'LAL', 'PHX', 'BKN']

# Load player features (processed player stats CSV)
features_df = pd.read_csv('processed_player_stats.csv')

# Get list of active players
all_players = players.get_active_players()

training_rows = []

for count, player in enumerate(all_players, 1):
    player_id = player['id']
    player_name = player['full_name']
    print(f"Processing {count}/{len(all_players)}: {player_name}")

    try:
        gamelog = playergamelog.PlayerGameLog(player_id=player_id, season='2023-24', season_type_all_star='Regular Season')
        df_games = gamelog.get_data_frames()[0]
    except Exception as e:
        print(f"Could not get game log for {player_name}: {e}")
        continue

    if df_games.empty:
        print(f"No games for {player_name}")
        continue

    for _, game in df_games.iterrows():
        # Extract matchup info to get opponent and home/away
        matchup = game['MATCHUP']  # e.g. "LAL @ BOS" or "BOS vs. LAL"
        parts = matchup.split(' ')
        player_team = parts[0]
        vs_or_at = parts[1]
        opponent = parts[2]
        home_away = 'home' if vs_or_at == 'vs.' else 'away'

        # Determine defense tier for opponent
        if opponent in top10:
            tier = 'top10'
        elif opponent in bottom10:
            tier = 'bottom10'
        else:
            tier = 'mid'

        # Find player's feature row
        player_feats = features_df[features_df['player'] == player_name]
        if player_feats.empty:
            print(f"No features found for {player_name}, skipping game")
            continue

        # Extract relevant feature columns for this tier and location
        feature_cols = [col for col in features_df.columns if col.startswith(f'{tier}_{home_away}')]
        input_features = player_feats.iloc[0][feature_cols].to_dict()

        # Actual stats (targets)
        targets = {
            'points': game.get('PTS', 0),
            'rebounds': game.get('REB', 0),
            'assists': game.get('AST', 0),
            'steals': game.get('STL', 0),
            'blocks': game.get('BLK', 0),
            'turnovers': game.get('TO', 0)
        }

        # Combine all info into one row
        training_row = {
            'player': player_name,
            'opponent': opponent,
            'home_away': home_away,
            **input_features,
            **targets
        }
        training_rows.append(training_row)

    # Be kind to NBA servers
    time.sleep(0.6)

# Create DataFrame and save CSV
training_df = pd.DataFrame(training_rows)
training_df.to_csv('training_dataset.csv', index=False)

print("Training dataset created and saved to training_dataset.csv")
print(training_df.head())

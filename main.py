import json
import time
import pandas as pd
from nba_api.stats.static import players

def get_team_def_ratings_from_csv(csv_path='team_def_ratings.csv'):
    df = pd.read_csv(csv_path)
    df_sorted = df.sort_values('DEF_RATING')
    top10 = df_sorted.head(10)['TEAM_ABBREVIATION'].tolist()
    bottom10 = df_sorted.tail(10)['TEAM_ABBREVIATION'].tolist()
    mid = df_sorted.iloc[10:20]['TEAM_ABBREVIATION'].tolist()
    return top10, mid, bottom10

def classify_defense(opponent_abbr, top10, mid, bottom10):
    if opponent_abbr in top10:
        return 'top10'
    elif opponent_abbr in bottom10:
        return 'bottom10'
    else:
        return 'mid'

def fetch_and_process_player(player_dict, top10, mid, bottom10, season='2023-24'):
    from nba_api.stats.endpoints import playergamelog

    player_id = player_dict['id']
    player_name = player_dict['full_name']

    try:
        gamelog = playergamelog.PlayerGameLog(player_id=player_id, season=season, season_type_all_star='Regular Season')
        df = gamelog.get_data_frames()[0]
    except Exception as e:
        print(f"Error fetching game log for {player_name}: {e}")
        return None

    if df.empty:
        return None

    expected_columns = {
        'GAME_DATE': 'date',
        'MATCHUP': 'matchup',
        'WL': 'win_loss',
        'MIN': 'minutes',
        'PTS': 'points',
        'REB': 'rebounds',
        'AST': 'assists',
        'STL': 'steals',
        'BLK': 'blocks',
        'TO': 'turnovers',
        'FG3M': 'three_pt_made',
        'FG3A': 'three_pt_attempts',
        'FGA': 'fg_attempts',
        'FGM': 'fg_made',
        'FTA': 'ft_attempts',
        'FTM': 'ft_made'
    }

    # Add missing columns filled with 0
    for nba_col in expected_columns.keys():
        if nba_col not in df.columns:
            df[nba_col] = 0

    df = df.rename(columns=expected_columns)

    def extract_opp_and_location(row):
        matchup = row['matchup']
        parts = matchup.split(' ')
        player_team = parts[0]
        vs_or_at = parts[1]
        opponent = parts[2]
        home_away = 'home' if vs_or_at == 'vs.' else 'away'
        return opponent, home_away

    df[['opponent', 'home_away']] = df.apply(lambda r: pd.Series(extract_opp_and_location(r)), axis=1)
    df['defense_tier'] = df['opponent'].apply(lambda x: classify_defense(x, top10, mid, bottom10))

    agg_df = df.groupby(['defense_tier', 'home_away']).agg(
        games_played=('date', 'count'),
        points_avg=('points', 'mean'),
        rebounds_avg=('rebounds', 'mean'),
        assists_avg=('assists', 'mean'),
        steals_avg=('steals', 'mean'),
        blocks_avg=('blocks', 'mean'),
        turnovers_avg=('turnovers', 'mean')
    ).reset_index()

    player_stats = {
        "player": player_name,
        "team": player_dict.get('team_abbreviation', ''),
        "season": season
    }

    for tier in ['top10', 'mid', 'bottom10']:
        tier_data = agg_df[agg_df['defense_tier'] == tier]
        stats_by_location = {}

        for loc in ['home', 'away']:
            row = tier_data[tier_data['home_away'] == loc]
            if not row.empty:
                row_data = row.iloc[0].to_dict()
                row_data.pop('defense_tier', None)
                row_data.pop('home_away', None)
                for k in row_data:
                    if isinstance(row_data[k], float):
                        row_data[k] = round(row_data[k], 2)
                stats_by_location[loc] = row_data

        if stats_by_location:
            player_stats[f"stats_vs_{tier}_def"] = stats_by_location

    return player_stats

def main():
    print("Loading team defensive ratings from CSV...")
    top10, mid, bottom10 = get_team_def_ratings_from_csv()

    print(f"Top 10 defenses: {top10}")
    print(f"Mid defenses: {mid}")
    print(f"Bottom 10 defenses: {bottom10}")

    print("Fetching player list...")
    all_players = players.get_active_players()

    print(f"Total active players: {len(all_players)}")

    results = []
    count = 0

    for p in all_players:
        count += 1
        print(f"Processing {count}/{len(all_players)}: {p['full_name']}")

        stats = fetch_and_process_player(p, top10, mid, bottom10)
        if stats:
            results.append(stats)

        time.sleep(0.6)  # to avoid hitting rate limits

    with open("nba_player_stats_by_defense.json", "w") as f:
        json.dump(results, f, indent=2)

    print("Done! Output saved to nba_player_stats_by_defense.json")

if __name__ == "__main__":
    main()

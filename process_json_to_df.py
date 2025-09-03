import pandas as pd
import json

# Load your JSON
with open('nba_player_stats_by_defense.json') as f:
    data = json.load(f)

rows = []
for player in data:
    row = {
        'player': player['player'],
        'season': player['season']
    }

    # For each defense tier and location, add stats with prefix keys
    for tier in ['top10', 'mid', 'bottom10']:
        stats_vs_tier = player.get(f'stats_vs_{tier}_def', {})
        for loc in ['home', 'away']:
            loc_stats = stats_vs_tier.get(loc, {})
            for stat_name, value in loc_stats.items():
                # Use a consistent column naming scheme: e.g. top10_home_points_avg
                col_name = f'{tier}_{loc}_{stat_name}'
                row[col_name] = value

    rows.append(row)

# Create DataFrame, fill missing stats with 0
df = pd.DataFrame(rows).fillna(0)

# Save to CSV for later use
df.to_csv('processed_player_stats.csv', index=False)

print(df.head())

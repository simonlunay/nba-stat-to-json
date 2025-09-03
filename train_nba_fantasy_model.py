import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import joblib
import json

# Load your training dataset
df = pd.read_csv('training_dataset.csv')

# Extract the 'home_away' column separately
home_away = df['home_away']

# Drop columns that are not features and also drop 'home_away' here
X = df.drop(columns=['player', 'opponent', 'points', 'rebounds', 'assists', 'steals', 'blocks', 'turnovers', 'home_away'])

# One-hot encode 'home_away' and concatenate to features
home_away_dummies = pd.get_dummies(home_away, prefix='home_away', drop_first=True)
X = pd.concat([X, home_away_dummies], axis=1)

# Save feature columns order for later use in prediction
feature_columns = X.columns.tolist()
with open('feature_columns.json', 'w') as f:
    json.dump(feature_columns, f)

# Define your targets (all fantasy relevant stats)
y = df[['points', 'rebounds', 'assists', 'steals', 'blocks', 'turnovers']]

# Split data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize a multi-output regressor using Random Forest
model = MultiOutputRegressor(RandomForestRegressor(n_estimators=30, max_depth=8, random_state=42))

# Train the model
model.fit(X_train, y_train)

# Save the trained model
joblib.dump(model, 'nba_fantasy_model.joblib', compress=5)
print("Model saved!")

# Predict on the test set
y_pred = model.predict(X_test)

# Evaluate MAE for each fantasy stat
for i, stat in enumerate(y.columns):
    mae = mean_absolute_error(y_test.iloc[:, i], y_pred[:, i])
    print(f"MAE for {stat}: {mae:.2f}")

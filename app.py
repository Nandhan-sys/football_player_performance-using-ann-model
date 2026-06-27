from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import json
import os
import pandas as pd

app = Flask(__name__)

# Paths
BASE_DIR = r'C:\Users\91701\Downloads\archive'
MODEL_PATH = os.path.join(BASE_DIR, 'model.pkl')
SCALER_PATH = os.path.join(BASE_DIR, 'scaler.pkl')
FEATURE_INFO_PATH = os.path.join(BASE_DIR, 'feature_info.json')
CSV_PATH = os.path.join(BASE_DIR, 'fifa_world_cup_2026_player_performance.csv')

# Load model, scaler and feature info
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

with open(FEATURE_INFO_PATH, 'r') as f:
    feature_info = json.load(f)

FEATURE_NAMES = feature_info['feature_names']
LABEL_CLASSES = feature_info['label_classes']
CATEGORICAL_UNIQUE = feature_info['categorical_unique']

# Pre-compute dataset stats for visualization comparisons
print("Computing dataset statistics for visualizations...")
_df = pd.read_csv(CSV_PATH)
NUMERIC_COLS = [
    'minutes_played', 'goals', 'assists', 'shots', 'shots_on_target',
    'key_passes', 'pass_accuracy', 'successful_dribbles',
    'tackles', 'interceptions', 'clearances',
    'distance_covered_km', 'top_speed_kmh', 'stamina_score',
    'player_rating', 'performance_score', 'offensive_contribution',
    'defensive_contribution', 'possession_impact',
    'pressure_resistance', 'creativity_score',
    'consistency_score', 'clutch_performance_score'
]
# Averages by match result
DATASET_MEANS = {}
for result_val in ['W', 'L', 'D']:
    subset = _df[_df['match_result'] == result_val]
    DATASET_MEANS[result_val] = {col: round(float(subset[col].mean()), 2) for col in NUMERIC_COLS if col in subset.columns}

# Overall averages
OVERALL_MEANS = {col: round(float(_df[col].mean()), 2) for col in NUMERIC_COLS if col in _df.columns}

# Match result distribution
RESULT_DIST = _df['match_result'].value_counts().to_dict()

# Position distribution
POSITION_DIST = _df['position'].value_counts().to_dict()

del _df
print("Dataset stats ready.")


@app.route('/')
def index():
    return render_template('index.html', categorical=CATEGORICAL_UNIQUE)


@app.route('/api/dataset-stats')
def dataset_stats():
    return jsonify({
        'overall_means': OVERALL_MEANS,
        'result_means': DATASET_MEANS,
        'result_distribution': RESULT_DIST,
        'position_distribution': POSITION_DIST,
        'numeric_cols': NUMERIC_COLS
    })


@app.route('/predict', methods=['POST'])
def predict():
    data = request.json

    # Build a zero-filled feature vector
    feature_vector = {name: 0 for name in FEATURE_NAMES}

    # --- Numeric fields ---
    numeric_fields = [
        'age', 'jersey_number', 'height_cm', 'weight_kg', 'market_value_eur',
        'minutes_played', 'goals', 'assists', 'shots', 'shots_on_target',
        'expected_goals_xg', 'expected_assists_xa', 'key_passes',
        'successful_passes', 'total_passes', 'pass_accuracy',
        'dribbles_attempted', 'successful_dribbles', 'crosses',
        'successful_crosses', 'tackles', 'interceptions', 'clearances',
        'blocks', 'aerial_duels_won', 'aerial_duels_lost', 'recoveries',
        'defensive_actions', 'fouls_committed', 'fouls_suffered',
        'yellow_cards', 'red_cards', 'offsides', 'saves',
        'save_percentage', 'punches', 'clean_sheet', 'goals_conceded',
        'penalty_saves', 'distance_covered_km', 'sprint_distance_km',
        'top_speed_kmh', 'accelerations', 'decelerations', 'stamina_score',
        'player_rating', 'performance_score', 'offensive_contribution',
        'defensive_contribution', 'possession_impact', 'pressure_resistance',
        'creativity_score', 'consistency_score', 'clutch_performance_score',
        'player_of_match_awards'
    ]

    player_stats = {}
    for field in numeric_fields:
        if field in data and data[field] != '' and data[field] is not None:
            try:
                val = float(data[field])
                feature_vector[field] = val
                player_stats[field] = val
            except (ValueError, TypeError):
                feature_vector[field] = 0

    # --- Categorical one-hot fields ---
    for nat in [data.get('nationality', '')]:
        col = f'nationality_{nat}'
        if col in feature_vector:
            feature_vector[col] = 1

    team = data.get('team', '')
    col = f'team_{team}'
    if col in feature_vector:
        feature_vector[col] = 1

    pos = data.get('position', '')
    col = f'position_{pos}'
    if col in feature_vector:
        feature_vector[col] = 1

    if data.get('preferred_foot', '') == 'Right':
        feature_vector['preferred_foot_Right'] = 1

    for key, prefix in [('club_name', 'club_name'), ('stadium', 'stadium'),
                         ('city', 'city'), ('opponent_team', 'opponent_team'),
                         ('tournament_stage', 'tournament_stage')]:
        val = data.get(key, '')
        col = f'{prefix}_{val}'
        if col in feature_vector:
            feature_vector[col] = 1

    # Build ordered feature array
    x = np.array([feature_vector[name] for name in FEATURE_NAMES], dtype=float).reshape(1, -1)
    x_scaled = scaler.transform(x)

    # Predict
    probs = model.predict(x_scaled)[0]
    predicted_idx = int(np.argmax(probs))
    predicted_label = LABEL_CLASSES[predicted_idx]

    label_map = {'D': 'Draw', 'L': 'Loss', 'W': 'Win'}
    result_label = label_map.get(predicted_label, predicted_label)
    confidence_map = {label_map.get(LABEL_CLASSES[i], LABEL_CLASSES[i]): float(probs[i])
                      for i in range(len(LABEL_CLASSES))}

    # Build radar data for visualization
    radar_keys = [
        'offensive_contribution', 'defensive_contribution',
        'creativity_score', 'pressure_resistance',
        'consistency_score', 'clutch_performance_score',
        'performance_score', 'stamina_score'
    ]
    radar_player = [round(player_stats.get(k, 0), 1) for k in radar_keys]
    radar_win_avg = [round(DATASET_MEANS['W'].get(k, 0), 1) for k in radar_keys]
    radar_labels = [
        'Offensive', 'Defensive', 'Creativity', 'Pressure Res.',
        'Consistency', 'Clutch', 'Performance', 'Stamina'
    ]

    # Key stats comparison
    bar_keys = ['goals', 'assists', 'shots', 'key_passes', 'tackles',
                'pass_accuracy', 'distance_covered_km', 'top_speed_kmh']
    bar_labels = ['Goals', 'Assists', 'Shots', 'Key Passes', 'Tackles',
                  'Pass Acc %', 'Distance (km)', 'Top Speed (km/h)']
    bar_player = [round(player_stats.get(k, 0), 2) for k in bar_keys]
    bar_avg = [round(OVERALL_MEANS.get(k, 0), 2) for k in bar_keys]

    return jsonify({
        'prediction': result_label,
        'confidence': confidence_map,
        'raw_label': predicted_label,
        'viz': {
            'radar': {
                'labels': radar_labels,
                'player': radar_player,
                'win_avg': radar_win_avg
            },
            'bar': {
                'labels': bar_labels,
                'player': bar_player,
                'dataset_avg': bar_avg
            },
            'dataset_means': DATASET_MEANS,
            'result_distribution': RESULT_DIST
        }
    })


if __name__ == '__main__':
    app.run(debug=False, port=5000, use_reloader=False)

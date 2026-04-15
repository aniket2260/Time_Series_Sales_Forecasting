import json
import os
import pickle

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(__file__)
DATA_FILE = os.path.join(BASE_DIR, 'sales.csv')
MODEL_FILE = os.path.join(BASE_DIR, 'random_forest_model.pkl')
METADATA_FILE = os.path.join(BASE_DIR, 'model_metadata.json')

FEATURE_COLUMNS = [
    'item_id',
    'day_of_week',
    'month',
    'day',
    'is_weekend',
]
TARGET_COLUMN = 'price'


def load_sales_data():
    df = pd.read_csv(DATA_FILE)
    df['date'] = pd.to_datetime(df['date'], format='%d-%m-%Y', errors='coerce')
    if df['date'].isna().any():
        raise ValueError('Some date values in sales.csv could not be parsed. Use format dd-mm-YYYY.')
    df['day_of_week'] = df['date'].dt.weekday
    df['month'] = df['date'].dt.month
    df['day'] = df['date'].dt.day
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    return df


def train_model():
    print('Loading data...')
    df = load_sales_data()
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print('Training RandomForestRegressor...')
    model = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    print('Evaluating model...')
    y_pred = model.predict(X_test)
    metrics = {
        'mae': float(mean_absolute_error(y_test, y_pred)),
        'mse': float(mean_squared_error(y_test, y_pred)),
        'r2': float(r2_score(y_test, y_pred)),
        'training_rows': int(len(df)),
        'feature_columns': FEATURE_COLUMNS,
    }

    print('Saving model to', MODEL_FILE)
    with open(MODEL_FILE, 'wb') as f:
        pickle.dump(model, f)

    metadata = {
        'feature_names': FEATURE_COLUMNS,
        'target_name': TARGET_COLUMN,
        'training_rows': metrics['training_rows'],
        'metrics': metrics,
    }
    print('Saving metadata to', METADATA_FILE)
    with open(METADATA_FILE, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)

    print('Training complete:')
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    train_model()

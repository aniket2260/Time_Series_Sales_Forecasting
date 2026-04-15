from flask import Flask, request, jsonify, Response
import os
import pickle
import json
import pandas as pd

app = Flask(__name__)
SWAGGER_UI_HTML = '''<!DOCTYPE html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Sales Forecast API Docs</title>
    <link rel="stylesheet" href="https://unpkg.com/swagger-ui-dist/swagger-ui.css" />
  </head>
  <body>
    <div id="swagger-ui"></div>
    <script src="https://unpkg.com/swagger-ui-dist/swagger-ui-bundle.js"></script>
    <script>
      window.onload = function () {
        SwaggerUIBundle({
          url: '/openapi.json',
          dom_id: '#swagger-ui',
          presets: [SwaggerUIBundle.presets.apis],
          layout: 'BaseLayout',
        });
      };
    </script>
  </body>
</html>'''

OPENAPI_SPEC = {
    'openapi': '3.0.0',
    'info': {
        'title': 'Sales Forecasting API',
        'version': '1.0.0',
        'description': 'Flask API for item price predictions.',
    },
    'paths': {
        '/health': {
            'get': {
                'summary': 'Health check',
                'responses': {
                    '200': {
                        'description': 'Service health information',
                        'content': {
                            'application/json': {
                                'schema': {
                                    'type': 'object',
                                    'properties': {
                                        'status': {'type': 'string'},
                                        'model_loaded': {'type': 'boolean'},
                                    },
                                }
                            }
                        }
                    }
                }
            }
        },
        '/predict': {
            'post': {
                'summary': 'Predict item price',
                'requestBody': {
                    'required': True,
                    'content': {
                        'application/json': {
                            'schema': {
                                'oneOf': [
                                    {
                                        'type': 'object',
                                        'properties': {
                                            'date': {'type': 'string', 'example': '01-01-2019'},
                                            'item_id': {'type': 'integer', 'example': 3},
                                        },
                                        'required': ['date', 'item_id'],
                                    },
                                    {
                                        'type': 'array',
                                        'items': {
                                            'type': 'object',
                                            'properties': {
                                                'date': {'type': 'string', 'example': '01-01-2019'},
                                                'item_id': {'type': 'integer', 'example': 3},
                                            },
                                            'required': ['date', 'item_id'],
                                        }
                                    }
                                ]
                            }
                        }
                    }
                },
                'responses': {
                    '200': {
                        'description': 'Predicted prices',
                        'content': {
                            'application/json': {
                                'schema': {
                                    'type': 'object',
                                    'properties': {
                                        'predictions': {
                                            'type': 'array',
                                            'items': {'type': 'number'},
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
BASE_DIR = os.path.dirname(__file__)
MODEL_FILE = os.path.join(BASE_DIR, 'random_forest_model.pkl')
METADATA_FILE = os.path.join(BASE_DIR, 'model_metadata.json')

model = None
metadata = {}


def load_model():
    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_FILE}. Run `python train_model.py` to create it."
        )

    with open(MODEL_FILE, 'rb') as file:
        loaded_model = pickle.load(file)

    loaded_metadata = {}
    if os.path.exists(METADATA_FILE):
        with open(METADATA_FILE, 'r', encoding='utf-8') as file:
            loaded_metadata = json.load(file)

    return loaded_model, loaded_metadata


try:
    model, metadata = load_model()
    print('Model loaded successfully.')
except FileNotFoundError as error:
    print(str(error))


def prepare_input(data):
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        raise ValueError('JSON payload must be a list of objects or a single object.')

    df = pd.DataFrame(data)
    if df.empty:
        raise ValueError('Input JSON is empty.')

    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'], format='%d-%m-%Y', errors='coerce')
        if df['date'].isna().any():
            raise ValueError('One or more date values are invalid. Use format dd-mm-YYYY.')
        df['day_of_week'] = df['date'].dt.weekday
        df['month'] = df['date'].dt.month
        df['day'] = df['date'].dt.day
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)

    if 'item_id' in df.columns:
        df['item_id'] = df['item_id'].astype(int)
    # Removed price handling since it's the target

    feature_names = metadata.get(
        'feature_names',
        ['item_id', 'price', 'day_of_week', 'month', 'day', 'is_weekend'],
    )
    missing = [col for col in feature_names if col not in df.columns]
    if missing:
        raise ValueError(f'Missing required feature columns: {missing}')

    return df[feature_names]


@app.route('/', methods=['GET'])
def swagger_ui():
    return Response(SWAGGER_UI_HTML, mimetype='text/html')


@app.route('/openapi.json', methods=['GET'])
def openapi_json():
    return jsonify(OPENAPI_SPEC)


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'model_loaded': model is not None})


@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({
            'error': 'Model is not available. Run `python train_model.py` first to generate random_forest_model.pkl.',
        }), 503

    if not request.is_json:
        return jsonify({'error': 'Request must be application/json.'}), 400

    data = request.get_json(force=True)
    try:
        prepared = prepare_input(data)
    except Exception as error:
        return jsonify({'error': str(error)}), 400

    predictions = model.predict(prepared)
    return jsonify({'predictions': predictions.tolist()})


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=int(os.environ.get('PORT', 5000)))

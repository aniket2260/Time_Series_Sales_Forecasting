# Sales Forecasting Flask App

This project is a Flask API for predicting item prices using a trained Random Forest model.

## Setup

1. Install Python dependencies:

```bash
pip install -r requirements.txt
```

2. Train the model:

```bash
python train_model.py
```

This generates `random_forest_model.pkl` and `model_metadata.json`.

3. Run the Flask app:

```bash
python app.py
```

The service runs on `http://0.0.0.0:5000`.

## API endpoints

- `GET /` — serves the Swagger UI for the API.
- `GET /openapi.json` — serves the raw OpenAPI specification.
- `GET /health` — checks that the app is running and whether the model loaded.
- `POST /predict` — predicts item prices.

Example request:

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '[{"date": "01-01-2019", "item_id": 3}]'
```

Example response:

```json
{
  "predictions": [29.22]
}
```

## Docker

Build and run with Docker:

```bash
docker build -t sales-forecast-app .
docker run -p 5000:5000 sales-forecast-app
```

## Deployment notes

- `Procfile` is included for Heroku-style deployments.
- If you deploy to a new host, run `python train_model.py` before starting the app, or copy `random_forest_model.pkl` into the project directory.

import requests
from datetime import date, timedelta
import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input
from django.shortcuts import render
from .models import WeatherData  # your DB model

# ----------------------------
# ML / NASA Data Helper Functions
# ----------------------------

def fetch_historical_weather(lat, lon, days=365):
    """Fetch historical weather data from NASA POWER API."""
    end_date = date.today() - timedelta(days=3)
    start_date = end_date - timedelta(days=days-1)

    url = "https://power.larc.nasa.gov/api/temporal/daily/point"
    params = {
        "parameters": "T2M,PRECTOT,WS2M",
        "start": start_date.strftime("%Y%m%d"),
        "end": end_date.strftime("%Y%m%d"),
        "latitude": lat,
        "longitude": lon,
        "community": "RE",
        "format": "JSON"
    }

    response = requests.get(url, params=params, timeout=10)
    response.raise_for_status()
    data = response.json().get("properties", {}).get("parameter", {})

    df = pd.DataFrame({
        "date": list(data.get("T2M", {}).keys()),
        "temp": list(data.get("T2M", {}).values()),
        "rain": [data.get("PRECTOT", {}).get(d, 0) for d in data.get("T2M", {}).keys()],
        "wind": [data.get("WS2M", {}).get(d, 0) for d in data.get("T2M", {}).keys()]
    })
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    return df

def store_weather_data(df, lat, lon):
    """Store weather data in SQLite DB."""
    for _, row in df.iterrows():
        WeatherData.objects.update_or_create(
            date=row['date'],
            latitude=lat,
            longitude=lon,
            defaults={'temp': row['temp'], 'rain': row['rain'], 'wind': row['wind']}
        )

def prepare_lstm_data(df, features=["temp", "rain", "wind"], past_days=30):
    """Prepare sequences for LSTM training."""
    X, y = [], []
    for i in range(len(df) - past_days):
        X.append(df[features].iloc[i:i+past_days].values)
        y.append(df[features].iloc[i+past_days].values)
    X, y = np.array(X), np.array(y)
    return X, y

def build_lstm_model(input_shape, num_features=3):
    """Build LSTM model to predict multiple features."""
    model = Sequential()
    model.add(Input(shape=input_shape))
    model.add(LSTM(50, activation='relu'))
    model.add(Dense(num_features))  # output layer for temp, rain, wind
    model.compile(optimizer='adam', loss='mse')
    return model

def predict_next_days(model, last_sequence, n_days=7):
    """Predict next n_days for all features."""
    predictions = []
    seq = last_sequence.copy()
    for _ in range(n_days):
        pred = model.predict(seq.reshape(1, *seq.shape), verbose=0)[0]
        predictions.append(pred)
        seq = np.vstack([seq[1:], pred])
    return np.array(predictions)

# ----------------------------
# Django View
# ----------------------------

def forecast_weather(request):
    forecast_table = []
    error = None

    if request.method == "POST":
        try:
            lat = float(request.POST.get("latitude"))
            lon = float(request.POST.get("longitude"))

            # 1. Fetch historical data
            df = fetch_historical_weather(lat, lon, days=365)
            store_weather_data(df, lat, lon)

            # 2. Prepare LSTM data
            features = ["temp", "rain", "wind"]
            X, y = prepare_lstm_data(df, features=features, past_days=30)

            # 3. Train LSTM model
            model = build_lstm_model((X.shape[1], X.shape[2]), num_features=len(features))
            model.fit(X, y, epochs=50, batch_size=16, verbose=0)

            # 4. Predict next 7 days
            last_seq = df[features].values[-30:]
            predictions = predict_next_days(model, last_seq, n_days=7)

            # 5. Build forecast table
            future_dates = pd.date_range(start=df["date"].iloc[-1] + pd.Timedelta(days=1), periods=7)
            for i, d in enumerate(future_dates):
                forecast_table.append({
                    "date": d.strftime("%Y-%m-%d"),
                    "temp": round(predictions[i][0], 2),
                    "rain": round(predictions[i][1], 2),
                    "wind": round(predictions[i][2], 2),
                })

        except Exception as e:
            error = f"Error: {e}"

    return render(request, "forecast/forecast.html", {"forecast_table": forecast_table, "error": error})

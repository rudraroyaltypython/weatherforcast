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

def prepare_lstm_data(df, feature="temp", past_days=30):
    data = df[feature].values
    X, y = [], []
    for i in range(len(data) - past_days):
        X.append(data[i:i+past_days])
        y.append(data[i+past_days])
    X, y = np.array(X), np.array(y)
    X = X.reshape((X.shape[0], X.shape[1], 1))
    return X, y

def build_lstm_model(input_shape):
    model = Sequential()
    model.add(Input(shape=input_shape))  # Recommended Input layer
    model.add(LSTM(50, activation='relu'))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    return model

def predict_next_days(model, last_sequence, n_days=7):
    predictions = []
    seq = last_sequence.copy()
    for _ in range(n_days):
        pred = model.predict(seq.reshape(1, len(seq),1), verbose=0)[0][0]
        predictions.append(pred)
        seq = np.append(seq[1:], pred)
    return predictions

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

            # 1. Fetch historical data from NASA POWER API
            df = fetch_historical_weather(lat, lon, days=365)
            store_weather_data(df, lat, lon)

            # 2. Prepare LSTM data for Temperature
            X, y = prepare_lstm_data(df, feature="temp", past_days=30)

            # 3. Train LSTM model
            model = build_lstm_model((X.shape[1], X.shape[2]))
            model.fit(X, y, epochs=50, batch_size=16, verbose=0)

            # 4. Predict next 7 days (Temperature only)
            last_seq = df["temp"].values[-30:]
            temp_predictions = predict_next_days(model, last_seq, n_days=7)

            # 5. Build forecast table with Temperature, Rain, Wind
            future_dates = pd.date_range(start=df["date"].iloc[-1] + pd.Timedelta(days=1), periods=7)
            for i, d in enumerate(future_dates):
                forecast_table.append({
                    "date": d.strftime("%Y-%m-%d"),
                    "temp": round(temp_predictions[i], 2),
                    # For future Rain/Wind we can use last available values
                    "rain": df["rain"].iloc[-1],
                    "wind": df["wind"].iloc[-1],
                })

        except Exception as e:
            error = f"Error: {e}"

    return render(request, "forecast/forecast.html", {"forecast_table": forecast_table, "error": error})


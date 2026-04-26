import pandas as pd
import numpy as np
import glob
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import os
print(os.getcwd())
results = []

files = glob.glob("data/*.csv")

for file in files:

    station = file.split("/")[-1].replace(".csv","")
    print("Training for:", station)

    df = pd.read_csv(file)

    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.sort_values("Date")

    features = [
        "Biochemical Oxygen Demand",
        "Conductivity",
        "Temperature",
        "Turbidity",
        "Dissolved Oxygen",
        "Nitrate",
        "pH",
        "Rainfall"
    ]

    target = "WQI"

    scaler = MinMaxScaler()

    X = scaler.fit_transform(df[features])
    y = df[target].values

    # create sequences
    def create_sequences(X, y, window=6):
        Xs, ys = [], []
        for i in range(len(X)-window):
            Xs.append(X[i:i+window])
            ys.append(y[i+window])
        return np.array(Xs), np.array(ys)

    X_seq, y_seq = create_sequences(X, y)

    split = int(0.8*len(X_seq))

    X_train, X_test = X_seq[:split], X_seq[split:]
    y_train, y_test = y_seq[:split], y_seq[split:]

    model = Sequential([
        LSTM(64, input_shape=(X_train.shape[1], X_train.shape[2])),
        Dense(1)
    ])

    model.compile(optimizer='adam', loss='mse')

    model.fit(X_train, y_train, epochs=50, batch_size=32, verbose=0)

    pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))

    results.append({
        "Station": station,
        "MAE": mae,
        "RMSE": rmse
    })

results_df = pd.DataFrame(results)

print(results_df)

results_df.to_csv("LSTM_station_results.csv", index=False)
# ====================================
# 1. Import Libraries
# ====================================

import pandas as pd
import numpy as np
import glob
import os

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, LSTM, Dense, Bidirectional


# ====================================
# 2. Store Results
# ====================================

results = []


# ====================================
# 3. Load All Station Files
# ====================================

files = glob.glob("data/*.csv")


for file in files:

    station = os.path.basename(file).replace(".csv","")

    print("Training for:", station)

    df = pd.read_csv(file)

    # ====================================
    # 4. Date Processing
    # ====================================

    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date"])
    df = df.sort_values("Date")

    df = df.bfill()


    # ====================================
    # 5. Feature Selection
    # ====================================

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


    # ====================================
    # 6. Normalize Data
    # ====================================

    scaler = MinMaxScaler()

    X = scaler.fit_transform(df[features])
    y = df[target].values


    # ====================================
    # 7. Create Sequences
    # ====================================

    def create_sequences(X, y, window=10):

        Xs, ys = [], []

        for i in range(len(X) - window):
            Xs.append(X[i:i+window])
            ys.append(y[i+window])

        return np.array(Xs), np.array(ys)


    X_seq, y_seq = create_sequences(X, y)


    # ====================================
    # 8. Train/Test Split
    # ====================================

    split = int(0.8 * len(X_seq))

    X_train = X_seq[:split]
    X_test = X_seq[split:]

    y_train = y_seq[:split]
    y_test = y_seq[split:]


    # ====================================
    # 9. CNN + BiLSTM Model
    # ====================================

    model = Sequential()

    model.add(
        Conv1D(
            filters=64,
            kernel_size=2,
            activation="relu",
            input_shape=(X_train.shape[1], X_train.shape[2])
        )
    )

    model.add(MaxPooling1D(pool_size=2))

    model.add(
        Bidirectional(
            LSTM(64)
        )
    )

    model.add(Dense(1))


    model.compile(
        optimizer="adam",
        loss="mse"
    )


    # ====================================
    # 10. Train Model
    # ====================================

    model.fit(
        X_train,
        y_train,
        epochs=50,
        batch_size=32,
        verbose=0
    )


    # ====================================
    # 11. Prediction
    # ====================================

    pred = model.predict(X_test)


    # ====================================
    # 12. Evaluation
    # ====================================

    mae = mean_absolute_error(y_test, pred)

    rmse = np.sqrt(mean_squared_error(y_test, pred))


    results.append({
        "Station": station,
        "MAE": mae,
        "RMSE": rmse
    })


# ====================================
# 13. Save Results
# ====================================

results_df = pd.DataFrame(results)

print(results_df)

results_df.to_csv("CNN_BiLSTM_station_results.csv", index=False)
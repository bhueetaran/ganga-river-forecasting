import pandas as pd
import numpy as np
import glob
import os

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

from tensorflow.keras.layers import Input, Conv1D, MaxPooling1D
from tensorflow.keras.layers import Bidirectional, LSTM, Dense, Dropout
from tensorflow.keras.layers import Attention
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping


results = []

files = glob.glob("data/*.csv")

for file in files:

    station = os.path.basename(file).replace(".csv","")
    print("Training for:", station)

    df = pd.read_csv(file)

    # -------------------------
    # Date processing
    # -------------------------

    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date"])
    df = df.sort_values("Date")

    df = df.bfill()

    # -------------------------
    # Lag features
    # -------------------------

    df["Rain_lag3"] = df["Rainfall"].shift(3)
    df["Rain_lag7"] = df["Rainfall"].shift(7)
    df["DO_lag3"] = df["Dissolved Oxygen"].shift(3)

    df = df.bfill()

    # -------------------------
    # Feature selection
    # -------------------------

    features = [
        "Conductivity",
        "Temperature",
        "Nitrate",
        "Rainfall",
        "Rain_lag3",
        "Rain_lag7"
    ]

    targets = [
        "Dissolved Oxygen",
        "Biochemical Oxygen Demand",
        "pH",
        "Turbidity",
        "WQI"
    ]

    scaler = MinMaxScaler()

    X = scaler.fit_transform(df[features])
    y = df[targets].values

    # -------------------------
    # Create sequences
    # -------------------------

    def create_sequences(X, y, window=20):

        Xs = []
        ys = []

        for i in range(len(X)-window):
            Xs.append(X[i:i+window])
            ys.append(y[i+window])

        return np.array(Xs), np.array(ys)

    X_seq, y_seq = create_sequences(X, y)

    # -------------------------
    # Train / Test split
    # -------------------------

    split = int(0.8*len(X_seq))

    X_train = X_seq[:split]
    X_test = X_seq[split:]

    y_train = y_seq[:split]
    y_test = y_seq[split:]

    # -------------------------
    # CNN-BiLSTM-Attention model
    # -------------------------

    inputs = Input(shape=(X_train.shape[1], X_train.shape[2]))

    x = Conv1D(128, 2, activation="relu")(inputs)

    x = MaxPooling1D(2)(x)

    x = Bidirectional(LSTM(64, return_sequences=True))(x)

    attention = Attention()([x, x])

    x = Bidirectional(LSTM(32))(attention)

    x = Dropout(0.3)(x)

    outputs = Dense(len(targets))(x)

    model = Model(inputs, outputs)

    model.compile(
        optimizer="adam",
        loss="mse"
    )

    # -------------------------
    # Early stopping
    # -------------------------

    early = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    )

    # -------------------------
    # Train model
    # -------------------------

    model.fit(
        X_train,
        y_train,
        epochs=150,
        batch_size=32,
        validation_split=0.1,
        callbacks=[early],
        verbose=0
    )

    # -------------------------
    # Prediction
    # -------------------------

    pred = model.predict(X_test)

    # -------------------------
    # Evaluation
    # -------------------------

    row = {"Station": station}

    for i, param in enumerate(targets):

        mae = mean_absolute_error(y_test[:,i], pred[:,i])
        rmse = np.sqrt(mean_squared_error(y_test[:,i], pred[:,i]))

        row[param+"_MAE"] = mae
        row[param+"_RMSE"] = rmse

    results.append(row)


results_df = pd.DataFrame(results)

print(results_df)

results_df.to_csv("CNN_BiLSTM_Attention_New.csv", index=False)
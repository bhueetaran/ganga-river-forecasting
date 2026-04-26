import pandas as pd
import numpy as np
import glob
import os

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from tensorflow.keras.layers import (
    Input, Conv1D, MaxPooling1D,
    Bidirectional, LSTM, Dense, Dropout,
    MultiHeadAttention, LayerNormalization, GlobalAveragePooling1D
)
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import tensorflow as tf


results = []

files = glob.glob("data/*.csv")

for file in files:

    station = os.path.basename(file).replace(".csv", "")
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
    df["DO_lag3"]   = df["Dissolved Oxygen"].shift(3)   # FIX: now included in features

    df = df.bfill()

    # -------------------------
    # Feature / target selection
    # -------------------------

    features = [
        "Conductivity",
        "Temperature",
        "Nitrate",
        "Rainfall",
        "Rain_lag3",
        "Rain_lag7",
        "DO_lag3",          # FIX: was created but never used before
    ]

    targets = [
        "Dissolved Oxygen",
        "Biochemical Oxygen Demand",
        "pH",
        "Turbidity",
        "WQI"
    ]

    # -------------------------
    # FIX #1: Scale BOTH features AND targets
    # -------------------------

    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()           # <-- NEW: separate scaler for targets

    X = scaler_X.fit_transform(df[features])
    y = scaler_y.fit_transform(df[targets])   # <-- targets now in [0,1]

    # -------------------------
    # Create sequences
    # -------------------------

    def create_sequences(X, y, window=20):
        Xs, ys = [], []
        for i in range(len(X) - window):
            Xs.append(X[i:i + window])
            ys.append(y[i + window])
        return np.array(Xs), np.array(ys)

    X_seq, y_seq = create_sequences(X, y)

    # -------------------------
    # Train / Test split
    # -------------------------

    split = int(0.8 * len(X_seq))

    X_train, X_test = X_seq[:split], X_seq[split:]
    y_train, y_test = y_seq[:split], y_seq[split:]

    # -------------------------
    # FIX #2: Proper CNN-BiLSTM-MultiHeadAttention model
    # -------------------------

    inputs = Input(shape=(X_train.shape[1], X_train.shape[2]))

    # CNN block — local feature extraction
    x = Conv1D(128, kernel_size=3, padding="same", activation="relu")(inputs)
    x = Conv1D(64,  kernel_size=3, padding="same", activation="relu")(x)
    x = MaxPooling1D(pool_size=2)(x)

    # BiLSTM block — captures temporal dependencies in both directions
    x = Bidirectional(LSTM(64, return_sequences=True))(x)

    # FIX: MultiHeadAttention (proper self-attention) instead of Attention()([x,x])
    attn_out = MultiHeadAttention(num_heads=4, key_dim=16)(x, x)
    attn_out = LayerNormalization()(attn_out + x)   # residual + layer norm

    # Second BiLSTM to summarise attended sequence
    x = Bidirectional(LSTM(32, return_sequences=True))(attn_out)

    # Pool across the time axis
    x = GlobalAveragePooling1D()(x)

    x = Dropout(0.3)(x)
    x = Dense(32, activation="relu")(x)

    outputs = Dense(len(targets), activation="sigmoid")(x)   # sigmoid keeps output in [0,1]

    model = Model(inputs, outputs)
    model.compile(optimizer="adam", loss="mse")
    model.summary()

    # -------------------------
    # Callbacks
    # -------------------------

    early = EarlyStopping(
        monitor="val_loss",
        patience=15,
        restore_best_weights=True
    )

    reduce_lr = ReduceLROnPlateau(         # NEW: reduces LR when plateau hit
        monitor="val_loss",
        factor=0.5,
        patience=7,
        min_lr=1e-6,
        verbose=0
    )

    # -------------------------
    # Train
    # -------------------------

    model.fit(
        X_train, y_train,
        epochs=200,
        batch_size=32,
        validation_split=0.1,
        callbacks=[early, reduce_lr],
        verbose=0
    )

    # -------------------------
    # Predict & inverse-transform
    # -------------------------

    pred_scaled = model.predict(X_test)

    # FIX: inverse-transform both predictions and ground truth back to original units
    pred  = scaler_y.inverse_transform(pred_scaled)
    y_true = scaler_y.inverse_transform(y_test)

    # -------------------------
    # Evaluation  (MAE, RMSE, R²)
    # -------------------------

    row = {"Station": station}

    for i, param in enumerate(targets):
        mae  = mean_absolute_error(y_true[:, i], pred[:, i])
        rmse = np.sqrt(mean_squared_error(y_true[:, i], pred[:, i]))
        r2   = r2_score(y_true[:, i], pred[:, i])           # NEW metric

        row[param + "_MAE"]  = round(mae,  4)
        row[param + "_RMSE"] = round(rmse, 4)
        row[param + "_R2"]   = round(r2,   4)

        print(f"  {param:35s}  MAE={mae:.3f}  RMSE={rmse:.3f}  R²={r2:.3f}")

    results.append(row)


results_df = pd.DataFrame(results)
print("\n", results_df)
results_df.to_csv("CNN_BiLSTM_Attention_Improved.csv", index=False)
print("Saved → CNN_BiLSTM_Attention_Improved.csv")

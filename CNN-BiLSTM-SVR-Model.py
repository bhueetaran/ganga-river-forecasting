import pandas as pd
import numpy as np
import glob
import os

from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.svm import SVR

from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Bidirectional, LSTM, Dense


results = []

files = glob.glob("data/*.csv")

for file in files:

    station = os.path.basename(file).replace(".csv", "")
    print("Training for:", station)

    df = pd.read_csv(file)

    # ---------------------------
    # Date processing
    # ---------------------------

    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date"])
    df = df.sort_values("Date")

    df = df.bfill()

    # ---------------------------
    # Feature selection
    # ---------------------------

    features = [
        
        "Conductivity",
        "Temperature",
        
        "Nitrate",
        "Rainfall"
    ]

    target = ["WQI","pH","Dissolved Oxygen", "Biochemical Oxygen Demand","Turbidity", ]

    scaler = MinMaxScaler()

    X = scaler.fit_transform(df[features])
    y = df[target].values


    # ---------------------------
    # Create sequences
    # ---------------------------

    def create_sequences(X, y, window=10):

        Xs = []
        ys = []

        for i in range(len(X) - window):
            Xs.append(X[i:i+window])
            ys.append(y[i+window])

        return np.array(Xs), np.array(ys)


    X_seq, y_seq = create_sequences(X, y)


    # ---------------------------
    # Train Test Split
    # ---------------------------

    split = int(0.8 * len(X_seq))

    X_train = X_seq[:split]
    X_test = X_seq[split:]

    y_train = y_seq[:split]
    y_test = y_seq[split:]


    # ---------------------------
    # CNN-BiLSTM model
    # ---------------------------

    model = Sequential()

    model.add(
        Conv1D(
            filters=64,
            kernel_size=2,
            activation="relu",
            input_shape=(X_train.shape[1], X_train.shape[2])
        )
    )

    model.add(MaxPooling1D(2))

    model.add(
        Bidirectional(
            LSTM(64)
        )
    )

    # Feature layer
    model.add(Dense(32, activation="relu"))

    # Final prediction layer
    model.add(Dense(1))

    model.compile(
        optimizer="adam",
        loss="mse"
    )


    # ---------------------------
    # Train CNN-BiLSTM
    # ---------------------------

    model.fit(
        X_train,
        y_train,
        epochs=50,
        batch_size=32,
        verbose=0
    )


    # ---------------------------
    # Extract deep features
    # ---------------------------

    feature_extractor = Model(
        inputs=model.inputs,
        outputs=model.layers[-2].output
    )

    X_train_features = feature_extractor.predict(X_train)
    X_test_features = feature_extractor.predict(X_test)


    # ---------------------------
    # Feature scaling for SVR
    # ---------------------------

    scaler_svr = StandardScaler()

    X_train_features = scaler_svr.fit_transform(X_train_features)
    X_test_features = scaler_svr.transform(X_test_features)


    # ---------------------------
    # SVR Model
    # ---------------------------

    svr = SVR(
        kernel="rbf",
        C=100,
        gamma=0.1,
        epsilon=0.01
    )

    svr.fit(X_train_features, y_train)

    pred = svr.predict(X_test_features)


    # ---------------------------
    # Evaluation
    # ---------------------------

    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))


    results.append({
        "Station": station,
        "MAE": mae,
        "RMSE": rmse
    })


# ---------------------------
# Save results
# ---------------------------

results_df = pd.DataFrame(results)

print(results_df)

results_df.to_csv("CNN_BiLSTM_SVR_results.csv", index=False)
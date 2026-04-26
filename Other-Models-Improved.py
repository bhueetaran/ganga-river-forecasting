import pandas as pd
import numpy as np
import glob
import os

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.svm import SVR
from sklearn.multioutput import MultiOutputRegressor

from tensorflow.keras.layers import (
    Input, Conv1D, MaxPooling1D,
    Bidirectional, LSTM, Dense, Dropout
)
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


files = glob.glob("data/*.csv")

targets = [
    "Dissolved Oxygen",
    "Biochemical Oxygen Demand",
    "pH",
    "Turbidity",
    "WQI"
]

feature_cols = [      
    "Conductivity",
    "Temperature",
    "Nitrate",
    "Rainfall"
]


def create_sequences(X, y, window=20):
    Xs, ys = [], []
    for i in range(len(X) - window):
        Xs.append(X[i:i + window])
        ys.append(y[i + window])
    return np.array(Xs), np.array(ys)


def evaluate_model(y_true_orig, pred_orig, station):
    """Evaluate in original (inverse-transformed) units."""
    row = {"Station": station}
    for i, param in enumerate(targets):
        mae  = mean_absolute_error(y_true_orig[:, i], pred_orig[:, i])
        rmse = np.sqrt(mean_squared_error(y_true_orig[:, i], pred_orig[:, i]))
        r2   = r2_score(y_true_orig[:, i], pred_orig[:, i])
        row[param + "_MAE"]  = round(mae,  4)
        row[param + "_RMSE"] = round(rmse, 4)
        row[param + "_R2"]   = round(r2,   4)
    return row


def load_and_preprocess(file):
    """Common data loading, cleaning, scaling, and sequencing."""
    df = pd.read_csv(file)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date").bfill()

    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()       

    X = scaler_X.fit_transform(df[feature_cols])
    y = scaler_y.fit_transform(df[targets])

    X_seq, y_seq = create_sequences(X, y)

    split = int(0.8 * len(X_seq))

    return (
        X_seq[:split], X_seq[split:],
        y_seq[:split], y_seq[split:],
        scaler_y                    
    )



def build_lstm(input_shape):
    inputs = Input(shape=input_shape)
    x = LSTM(64, return_sequences=True)(inputs)
    x = LSTM(32)(x)
    x = Dropout(0.2)(x)
    outputs = Dense(len(targets), activation="sigmoid")(x)
    model = Model(inputs, outputs)
    model.compile(optimizer="adam", loss="mse")
    return model


def build_bilstm(input_shape):
    inputs = Input(shape=input_shape)
    x = Bidirectional(LSTM(64, return_sequences=True))(inputs)
    x = Bidirectional(LSTM(32))(x)
    x = Dropout(0.2)(x)
    outputs = Dense(len(targets), activation="sigmoid")(x)
    model = Model(inputs, outputs)
    model.compile(optimizer="adam", loss="mse")
    return model


def build_cnn_bilstm(input_shape):
    inputs = Input(shape=input_shape)
    x = Conv1D(128, 3, padding="same", activation="relu")(inputs)
    x = MaxPooling1D(2)(x)
    x = Bidirectional(LSTM(64, return_sequences=True))(x)  
    x = Bidirectional(LSTM(32))(x)
    x = Dropout(0.2)(x)
    outputs = Dense(len(targets), activation="sigmoid")(x)
    model = Model(inputs, outputs)
    model.compile(optimizer="adam", loss="mse")
    return model



def train_model(model_builder, name):
    results = []

    for file in files:
        station = os.path.basename(file).replace(".csv", "")
        print(f"{name} training: {station}")

        X_train, X_test, y_train, y_test, scaler_y = load_and_preprocess(file)

        model = model_builder((X_train.shape[1], X_train.shape[2]))

        early = EarlyStopping(
            monitor="val_loss", patience=15, restore_best_weights=True
        )
        reduce_lr = ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=7, min_lr=1e-6, verbose=0
        )

        model.fit(
            X_train, y_train,
            epochs=200,
            batch_size=32,
            validation_split=0.1,
            callbacks=[early, reduce_lr],
            verbose=0
        )

        pred_scaled = model.predict(X_test)

        
        pred   = scaler_y.inverse_transform(pred_scaled)
        y_true = scaler_y.inverse_transform(y_test)

        row = evaluate_model(y_true, pred, station)
        results.append(row)

    results_df = pd.DataFrame(results)
    results_df.to_csv(f"{name}_Improved.csv", index=False)
    print(f"{name} saved → {name}_Improved.csv\n")



train_model(build_lstm,      "LSTM")
train_model(build_bilstm,    "BiLSTM")
train_model(build_cnn_bilstm,"CNN_BiLSTM")



results = []

for file in files:

    station = os.path.basename(file).replace(".csv", "")
    print(f"CNN_BiLSTM_SVR training: {station}")

    X_train, X_test, y_train, y_test, scaler_y = load_and_preprocess(file)

    inputs = Input(shape=(X_train.shape[1], X_train.shape[2]))
    x = Conv1D(128, 3, padding="same", activation="relu")(inputs)
    x = MaxPooling1D(2)(x)
    x = Bidirectional(LSTM(64))(x)

    feature_extractor = Model(inputs, x)

    out_tmp = Dense(len(targets), activation="sigmoid")(x)
    pretrain_model = Model(inputs, out_tmp)
    pretrain_model.compile(optimizer="adam", loss="mse")

    early = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)

    pretrain_model.fit(
        X_train, y_train,
        epochs=100,
        batch_size=32,
        validation_split=0.1,
        callbacks=[early],
        verbose=0
    )

    extracted_train = feature_extractor.predict(X_train)
    extracted_test  = feature_extractor.predict(X_test)

    svr = MultiOutputRegressor(SVR(kernel="rbf", C=10, epsilon=0.1))
    svr.fit(extracted_train, y_train)

    pred_scaled = svr.predict(extracted_test)

    pred   = scaler_y.inverse_transform(pred_scaled)
    y_true = scaler_y.inverse_transform(y_test)

    row = evaluate_model(y_true, pred, station)
    results.append(row)


results_df = pd.DataFrame(results)
results_df.to_csv("CNN_BiLSTM_SVR_Improved.csv", index=False)
print("CNN_BiLSTM_SVR saved → CNN_BiLSTM_SVR_Improved.csv")

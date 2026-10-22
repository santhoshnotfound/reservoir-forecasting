import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from residual_pipeline import create_sequences  # reuse existing function


if __name__ == "__main__":
    train_residuals = pd.read_csv("results/train_residuals.csv", index_col=0).iloc[:, 0]
    static_test_residuals = pd.read_csv("results/static_test_residuals.csv", index_col=0).iloc[:, 0]

    scaler = MinMaxScaler(feature_range=(-1, 1))
    train_scaled = scaler.fit_transform(train_residuals.values.reshape(-1, 1))
    static_test_scaled = scaler.transform(static_test_residuals.values.reshape(-1, 1))

    LOOKBACK = 6

    combined_scaled = np.concatenate([train_scaled[-LOOKBACK:], static_test_scaled])

    X_train, y_train = create_sequences(train_scaled, LOOKBACK)
    X_test_static, y_test_static = create_sequences(combined_scaled, LOOKBACK)

    print("X_train shape:", X_train.shape)
    print("X_test_static shape:", X_test_static.shape)
    print("y_test_static shape:", y_test_static.shape)

    np.save("results/X_test_static.npy", X_test_static)
    np.save("results/y_test_static.npy", y_test_static)
    print("Saved static sequence arrays to results/")
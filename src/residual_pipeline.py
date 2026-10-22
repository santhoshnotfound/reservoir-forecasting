import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def scale_residuals(train_residuals, test_residuals):
    """
    Fits MinMaxScaler on TRAIN residuals only, transforms both.
    Returns scaled arrays + the fitted scaler (needed later to invert).
    """
    scaler = MinMaxScaler(feature_range=(-1, 1))
    train_scaled = scaler.fit_transform(train_residuals.values.reshape(-1, 1))
    test_scaled = scaler.transform(test_residuals.values.reshape(-1, 1))
    return train_scaled, test_scaled, scaler


def create_sequences(data, lookback):
    """
    Sliding window: each input is `lookback` past residuals,
    each target is the very next residual.
    """
    X, y = [], []
    for i in range(lookback, len(data)):
        X.append(data[i - lookback:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)


if __name__ == "__main__":
    train_residuals = pd.read_csv("results/train_residuals.csv", index_col=0).iloc[:, 0]
    test_residuals = pd.read_csv("results/test_residuals.csv", index_col=0).iloc[:, 0]

    train_scaled, test_scaled, scaler = scale_residuals(train_residuals, test_residuals)

    LOOKBACK = 6  # months — data is monthly, keep this modest given small dataset

    # Seed test sequences with the tail of train so we don't lose the first
    # LOOKBACK test predictions
    combined_scaled = np.concatenate([train_scaled[-LOOKBACK:], test_scaled])

    X_train, y_train = create_sequences(train_scaled, LOOKBACK)
    X_test, y_test = create_sequences(combined_scaled, LOOKBACK)

    print("X_train shape:", X_train.shape)
    print("y_train shape:", y_train.shape)
    print("X_test shape:", X_test.shape)
    print("y_test shape:", y_test.shape)

    np.save("results/X_train.npy", X_train)
    np.save("results/y_train.npy", y_train)
    np.save("results/X_test.npy", X_test)
    np.save("results/y_test.npy", y_test)
    print("Saved sequence arrays to results/")

    # --- ACF diagnostic: check whether residuals still carry learnable ---
    # --- autocorrelation, or are statistically close to white noise.   ---
    from statsmodels.graphics.tsaplots import plot_acf
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    plot_acf(train_residuals, ax=axes[0], lags=20, title="ACF: Train Residuals")
    plot_acf(test_residuals, ax=axes[1], lags=15, title="ACF: Test Residuals")
    plt.tight_layout()
    plt.savefig("results/residual_acf.png")
    print("Saved results/residual_acf.png")
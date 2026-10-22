import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


def build_lstm(lookback):
    model = Sequential([
        LSTM(64, activation="tanh", return_sequences=True, input_shape=(lookback, 1)),
        Dropout(0.2),
        LSTM(32, activation="tanh"),
        Dense(16, activation="relu"),
        Dense(1, activation="linear")
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


if __name__ == "__main__":
    X_train = np.load("results/X_train.npy")
    y_train = np.load("results/y_train.npy")
    X_test = np.load("results/X_test.npy")
    y_test = np.load("results/y_test.npy")

    LOOKBACK = X_train.shape[1]

    X_train_lstm = X_train.reshape((X_train.shape[0], LOOKBACK, 1))
    X_test_lstm = X_test.reshape((X_test.shape[0], LOOKBACK, 1))

    model = build_lstm(LOOKBACK)

    es = EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
    history = model.fit(
        X_train_lstm, y_train,
        validation_split=0.15,
        epochs=200, batch_size=8,
        callbacks=[es], verbose=1
    )

    test_loss, test_mae = model.evaluate(X_test_lstm, y_test, verbose=0)
    print(f"\nTest MSE: {test_loss:.6f}, Test MAE: {test_mae:.6f}")

    y_pred = model.predict(X_test_lstm).flatten()
    np.save("results/lstm_test_pred.npy", y_pred)

    model.save("models/lstm_residual_model.keras")
    print("Saved model to models/lstm_residual_model.keras")

    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 4))
    plt.plot(history.history["loss"], label="train loss")
    plt.plot(history.history["val_loss"], label="val loss")
    plt.legend()
    plt.title("LSTM Training Loss")
    plt.savefig("results/lstm_loss_curve.png")
    print("Saved results/lstm_loss_curve.png")
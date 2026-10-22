import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


def build_ann(lookback):
    model = Sequential([
        Dense(64, activation="relu", input_shape=(lookback,)),
        Dropout(0.2),
        Dense(32, activation="relu"),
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
    model = build_ann(LOOKBACK)

    es = EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
    history = model.fit(
        X_train, y_train,
        validation_split=0.15,
        epochs=200, batch_size=8,
        callbacks=[es], verbose=1
    )

    test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest MSE: {test_loss:.6f}, Test MAE: {test_mae:.6f}")

    y_pred = model.predict(X_test).flatten()
    np.save("results/ann_test_pred.npy", y_pred)

    model.save("models/ann_residual_model.keras")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 4))
    plt.plot(history.history["loss"], label="train loss")
    plt.plot(history.history["val_loss"], label="val loss")
    plt.legend()
    plt.title("ANN Training Loss")
    plt.savefig("results/ann_loss_curve.png")
    print("Saved results/ann_loss_curve.png")
    print("Saved model to models/ann_residual_model.keras")
    print("Saved predictions to results/ann_test_pred.npy")
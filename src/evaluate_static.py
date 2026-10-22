import numpy as np
from tensorflow.keras.models import load_model

X_test_static = np.load("results/X_test_static.npy")
y_test_static = np.load("results/y_test_static.npy")

LOOKBACK = X_test_static.shape[1]
X_test_static_lstm = X_test_static.reshape((X_test_static.shape[0], LOOKBACK, 1))

ann_model = load_model("models/ann_residual_model.keras")
lstm_model = load_model("models/lstm_residual_model.keras")

ann_pred_static = ann_model.predict(X_test_static).flatten()
lstm_pred_static = lstm_model.predict(X_test_static_lstm).flatten()

ann_mse = np.mean((y_test_static - ann_pred_static) ** 2)
lstm_mse = np.mean((y_test_static - lstm_pred_static) ** 2)

print("y_test_static  : min=%.4f max=%.4f mean=%.4f std=%.4f" % (
    y_test_static.min(), y_test_static.max(), y_test_static.mean(), y_test_static.std()))
print("ANN pred       : min=%.4f max=%.4f mean=%.4f std=%.4f" % (
    ann_pred_static.min(), ann_pred_static.max(), ann_pred_static.mean(), ann_pred_static.std()))
print("LSTM pred      : min=%.4f max=%.4f mean=%.4f std=%.4f" % (
    lstm_pred_static.min(), lstm_pred_static.max(), lstm_pred_static.mean(), lstm_pred_static.std()))
print()
print("ANN  MSE (scaled):", ann_mse)
print("LSTM MSE (scaled):", lstm_mse)
print()
print("ANN  corr with y_test_static:", np.corrcoef(y_test_static, ann_pred_static)[0, 1])
print("LSTM corr with y_test_static:", np.corrcoef(y_test_static, lstm_pred_static)[0, 1])

np.save("results/ann_test_pred_static.npy", ann_pred_static)
np.save("results/lstm_test_pred_static.npy", lstm_pred_static)
print("\nSaved static predictions to results/")
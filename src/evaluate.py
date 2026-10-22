import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

from data_utils import load_and_reshape

LOOKBACK = 6

# --- Recreate train/test split (needed for actual test.index) ---
df = load_and_reshape("data/reservoir_raw.csv")
split_idx = int(len(df) * 0.85)
train, test = df.iloc[:split_idx], df.iloc[split_idx:]

# --- Load forecasts and residuals ---
rolling_pred = pd.read_csv("results/rolling_test_pred.csv", index_col=0).iloc[:, 0]
static_pred = pd.read_csv("results/static_test_pred.csv", index_col=0).iloc[:, 0]

test_residuals = pd.read_csv("results/test_residuals.csv", index_col=0).iloc[:, 0]
static_test_residuals = pd.read_csv("results/static_test_residuals.csv", index_col=0).iloc[:, 0]

actual_test = rolling_pred.values + test_residuals.values  # reconstruct true actuals

ann_pred_scaled = np.load("results/ann_test_pred.npy")
lstm_pred_scaled = np.load("results/lstm_test_pred.npy")
ann_pred_static_scaled = np.load("results/ann_test_pred_static.npy")
lstm_pred_static_scaled = np.load("results/lstm_test_pred_static.npy")

# --- Refit the SAME scaler used in Phase 3 (fit on train residuals only) ---
train_residuals = pd.read_csv("results/train_residuals.csv", index_col=0).iloc[:, 0]
scaler = MinMaxScaler(feature_range=(-1, 1))
scaler.fit(train_residuals.values.reshape(-1, 1))


def inverse(scaled_arr):
    return scaler.inverse_transform(scaled_arr.reshape(-1, 1)).flatten()


ann_resid = inverse(ann_pred_scaled)
lstm_resid = inverse(lstm_pred_scaled)
ann_resid_static = inverse(ann_pred_static_scaled)
lstm_resid_static = inverse(lstm_pred_static_scaled)

# --- Reconstruct final forecasts ---
rolling_only = rolling_pred.values
rolling_ann = rolling_pred.values + ann_resid
rolling_lstm = rolling_pred.values + lstm_resid

static_only = static_pred.values
static_ann = static_pred.values + ann_resid_static
static_lstm = static_pred.values + lstm_resid_static


# --- Metrics ---
def report(y_true, y_pred, label):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"{label:25s} RMSE={rmse:9.2f}  MAE={mae:9.2f}  R2={r2:7.4f}")
    return {"model": label, "RMSE": rmse, "MAE": mae, "R2": r2}


print("=== ROLLING ARM ===")
results = [
    report(actual_test, rolling_only, "SARIMA-rolling only"),
    report(actual_test, rolling_ann, "SARIMA-rolling + ANN"),
    report(actual_test, rolling_lstm, "SARIMA-rolling + LSTM"),
]

print("\n=== STATIC ARM ===")
results += [
    report(actual_test, static_only, "SARIMA-static only"),
    report(actual_test, static_ann, "SARIMA-static + ANN"),
    report(actual_test, static_lstm, "SARIMA-static + LSTM"),
]

pd.DataFrame(results).to_csv("results/metrics.csv", index=False)
print("\nSaved results/metrics.csv")

# --- Shared x-axis tick setup (avoids mdates/pandas datetime clash -> "1970" bug) ---
tick_positions = list(range(0, len(test.index), 6))
tick_labels = [test.index[i].strftime('%Y-%m') for i in tick_positions]

# --- Rolling arm plot (separate file) ---
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(test.index, actual_test, label="Actual", color="black", linewidth=1.5)
ax.plot(test.index, rolling_only, label="SARIMA-rolling", linestyle="--")
ax.plot(test.index, rolling_ann, label="+ ANN", alpha=0.8)
ax.plot(test.index, rolling_lstm, label="+ LSTM", alpha=0.8)
ax.set_title("Rolling Arm: Actual vs Predicted")
ax.legend()
ax.set_xticks(test.index[tick_positions])
ax.set_xticklabels(tick_labels, rotation=45)
plt.tight_layout()
plt.savefig("results/comparison_plot_rolling.png", dpi=150)
plt.close(fig)

# --- Static arm plot (separate file) ---
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(test.index, actual_test, label="Actual", color="black", linewidth=1.5)
ax.plot(test.index, static_only, label="SARIMA-static", linestyle="--")
ax.plot(test.index, static_ann, label="+ ANN", alpha=0.8)
ax.plot(test.index, static_lstm, label="+ LSTM", alpha=0.8)
ax.set_title("Static Arm: Actual vs Predicted")
ax.legend()
ax.set_xticks(test.index[tick_positions])
ax.set_xticklabels(tick_labels, rotation=45)
plt.tight_layout()
plt.savefig("results/comparison_plot_static.png", dpi=150)
plt.close(fig)

print("Saved results/comparison_plot_rolling.png and results/comparison_plot_static.png")

# --- Grouped RMSE bar chart (unchanged, still one combined file) ---
metrics_df = pd.DataFrame(results)
rolling_rmse = metrics_df[metrics_df["model"].str.contains("rolling")]["RMSE"].values
static_rmse = metrics_df[metrics_df["model"].str.contains("static")]["RMSE"].values
labels = ["SARIMA only", "+ ANN", "+ LSTM"]

x = np.arange(len(labels))
width = 0.35

fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(x - width / 2, rolling_rmse, width, label="Rolling arm")
ax.bar(x + width / 2, static_rmse, width, label="Static arm")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("RMSE")
ax.set_title("RMSE Comparison: Rolling vs Static Arm")
ax.legend()
plt.tight_layout()
plt.savefig("results/rmse_comparison.png", dpi=150)
plt.close(fig)
print("Saved results/rmse_comparison.png")
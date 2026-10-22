import pandas as pd
import pmdarima as pm
from statsmodels.tsa.statespace.sarimax import SARIMAX

from data_utils import load_and_reshape


def find_order(train_series, m=12):
    """
    Uses auto_arima to search for the best (p,d,q)(P,D,Q,m) order.
    """
    auto_model = pm.auto_arima(
        train_series,
        seasonal=True, m=m,
        d=None, D=None,
        trace=True,
        stepwise=True,
        suppress_warnings=True
    )
    print(auto_model.summary())
    return auto_model.order, auto_model.seasonal_order


def fit_sarima(train_series, order, seasonal_order):
    model = SARIMAX(
        train_series,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False
    ).fit(disp=False)
    return model


if __name__ == "__main__":
    df = load_and_reshape("data/reservoir_raw.csv")
    split_idx = int(len(df) * 0.85)
    train, test = df.iloc[:split_idx], df.iloc[split_idx:]

    order, seasonal_order = find_order(train["level"], m=12)
    print("Chosen order:", order, "seasonal_order:", seasonal_order)

    model = fit_sarima(train["level"], order, seasonal_order)

    train_pred = model.fittedvalues

    # --- Rolling (walk-forward) one-step-ahead forecast ---
    # Refits at every test step using all real history up to that point.
    # This is the primary forecast used throughout the project (Phase 2 fix).
    history = train["level"].copy()
    test_preds = []

    for date, actual_value in test["level"].items():
        step_model = SARIMAX(
            history,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False
        ).fit(disp=False)
        next_pred = step_model.forecast(steps=1).iloc[0]
        test_preds.append(next_pred)
        history = pd.concat([history, pd.Series([actual_value], index=[date])])

    test_pred = pd.Series(test_preds, index=test.index)

    train_residuals = train["level"] - train_pred
    test_residuals = test["level"] - test_pred

    print("\nTrain residuals stats:")
    print(train_residuals.describe())
    print("\nRolling test residuals stats:")
    print(test_residuals.describe())

    train_residuals.to_csv("results/train_residuals.csv")
    test_residuals.to_csv("results/test_residuals.csv")
    test_pred.to_csv("results/rolling_test_pred.csv")
    print("\nSaved rolling forecast residuals/predictions to results/")

    # --- Static forecast (original naive approach) — kept for comparison ---
    # Single 35-step-ahead forecast with no feedback from real test values.
    # Expected to show large, structured (non-noise) residuals, unlike the
    # rolling forecast above — this is intentional, used as a second arm to
    # show hybrid ANN/LSTM models DO help when SARIMA is naive/static, but
    # add nothing once SARIMA is properly rolling.
    static_model = SARIMAX(
        train["level"],
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False
    ).fit(disp=False)
    static_test_pred = static_model.get_forecast(steps=len(test)).predicted_mean

    static_test_residuals = test["level"] - static_test_pred
    static_test_residuals.to_csv("results/static_test_residuals.csv")
    static_test_pred.to_csv("results/static_test_pred.csv")
    print("\nStatic forecast residual stats:")
    print(static_test_residuals.describe())
    print("Saved static forecast artifacts to results/")

    # --- Diagnostic plot: rolling forecast vs actual ---
    import matplotlib.pyplot as plt
    plt.figure(figsize=(12, 5))
    plt.plot(train.index, train["level"], label="Train actual")
    plt.plot(test.index, test["level"], label="Test actual", color="black")
    plt.plot(test.index, test_pred, label="SARIMA forecast (rolling)", linestyle="--")
    plt.legend()
    plt.title("SARIMA Forecast vs Actual (Test Period)")
    plt.savefig("results/sarima_fit_check.png")
    print("Saved results/sarima_fit_check.png")
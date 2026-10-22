import pandas as pd
from statsmodels.tsa.stattools import adfuller


def load_and_reshape(path):
    """
    Loads a wide-format reservoir CSV (Year, Jan, Feb, ..., Dec)
    and reshapes it into a long-format monthly time series
    indexed by date, with a single 'level' column.
    """
    df = pd.read_csv(path)

    # Clean column headers like "Jan (in mcft)" -> "Jan"
    df.columns = [c.strip().split(" (")[0] for c in df.columns]

    long_df = df.melt(id_vars="Year", var_name="Month", value_name="level")

    month_map = {
        "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
        "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12
    }
    long_df["Month"] = long_df["Month"].map(month_map)

    long_df["date"] = pd.to_datetime(
        dict(year=long_df["Year"], month=long_df["Month"], day=1)
    )

    long_df = long_df.sort_values("date").set_index("date")[["level"]]
    long_df = long_df.asfreq("MS")  # enforce month-start frequency

    return long_df


def adf_report(series, label=""):
    """
    Runs the Augmented Dickey-Fuller test and prints a readable
    stationarity verdict. Returns the p-value.
    """
    result = adfuller(series.dropna())
    print(f"[{label}] ADF Statistic: {result[0]:.4f}, p-value: {result[1]:.4f}")
    if result[1] <= 0.05:
        print("  -> Stationary (reject H0)")
    else:
        print("  -> Non-stationary (fail to reject H0)")
    return result[1]


if __name__ == "__main__":
    df = load_and_reshape("data/reservoir_raw.csv")

    print(df.head())
    print(df.tail())
    print("Missing values:", df["level"].isna().sum())

    adf_report(df["level"], "raw")
    adf_report(df["level"].diff().dropna(), "1st-order diff")

    split_idx = int(len(df) * 0.85)
    train, test = df.iloc[:split_idx], df.iloc[split_idx:]
    print(f"Train: {train.index.min()} to {train.index.max()} ({len(train)} rows)")
    print(f"Test: {test.index.min()} to {test.index.max()} ({len(test)} rows)")

    import matplotlib.pyplot as plt
    df["level"].plot(figsize=(12, 4), title="Reservoir Level (2003-2021)")
    plt.savefig("results/raw_series_plot.png")
    print("Saved plot to results/raw_series_plot.png")
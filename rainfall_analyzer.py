"""PS No. 26: Rainfall Data Analyzer."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def fmt(v):
    return str(int(round(v))) if float(v).is_integer() else f"{v:.2f}"

def read_text(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except OSError:
        return None

def load_csv(path):
    try:
        raw = pd.read_csv(path, header=None, dtype=str)
    except FileNotFoundError:
        print(f"Error: File '{path}' not found.")
        return pd.DataFrame(columns=["Month", "Rainfall_mm"])
    except pd.errors.EmptyDataError:
        print("CSV file is empty.")
        return pd.DataFrame(columns=["Month", "Rainfall_mm"])
    if not raw.empty and str(raw.iloc[0, 0]).strip().lower() in ("month", "months"):
        raw = raw.iloc[1:].reset_index(drop=True)
    if raw.shape[1] < 2:
        raw[1] = np.nan
    nums = pd.to_numeric(raw[1], errors="coerce")
    rows, had_err = [], False
    for i in raw.index:
        m = "" if pd.isna(raw.iloc[i, 0]) else str(raw.iloc[i, 0]).strip()
        v = nums.iloc[i]
        if not m or pd.isna(v) or not np.isfinite(v):
            print(f"Row {i + 1} skipped: invalid Rainfall '{'' if pd.isna(raw.iloc[i, 1]) else raw.iloc[i, 1]}'.")
            had_err = True
        elif v < 0:
            print(f"Row {i + 1} skipped: Rainfall cannot be negative.")
            had_err = True
        else:
            rows.append((m, float(v)))
    df = pd.DataFrame(rows, columns=["Month", "Rainfall_mm"])
    if had_err:
        print(f"Valid rows: {len(df)} | Total: {fmt(df['Rainfall_mm'].sum())} mm")
    return df

def show_stats(df):
    if df.empty:
        return print("No valid rainfall data available.")
    m, r = df["Month"].to_numpy(), df["Rainfall_mm"].to_numpy(dtype=float)
    total, mean, std = np.sum(r), np.mean(r), np.std(r)
    if len(r) == 1:
        print(f"Total: {fmt(total)} mm | Mean: {mean:.2f} | Std Dev: {std:.2f}")
    else:
        print(f"Total: {fmt(total)} mm | Mean: {mean:.2f}")
        print(f"Max: {m[np.argmax(r)]} ({fmt(np.max(r))}) | Min: {m[np.argmin(r)]} ({fmt(np.min(r))})")
        print(f"Std Dev: {std:.2f}")
    heavy = m[r > 200]
    print(f"Heavy rainfall months: {', '.join(heavy)}" if len(heavy) else "No month above 200 mm")

def finish_plot(title, axis="both"):
    plt.title(title); plt.xlabel("Month"); plt.ylabel("Rainfall (mm)")
    plt.grid(axis=axis, linestyle="--", alpha=0.4); plt.legend(); plt.tight_layout()
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close()

def plot_trend(df):
    if df.empty:
        return print("No valid data to plot.")
    m, r = df["Month"].to_numpy(), df["Rainfall_mm"].to_numpy(dtype=float)
    x, mean, std = np.arange(len(m)), np.mean(r), np.std(r)
    plt.figure(figsize=(8, 4.5))
    plt.plot(x, r, marker="o", linewidth=2, label="Rainfall (mm)")
    plt.axhline(mean, color="green", linestyle="--", label=f"Mean ({mean:.2f} mm)")
    plt.fill_between(x, mean - std, mean + std, color="green", alpha=0.12, label=f"±1σ Band ({std:.2f})")
    plt.xticks(x, m)
    print("Line chart 'Monthly Rainfall Trend' displayed")
    finish_plot("Monthly Rainfall Trend")

def compare_plot(df):
    if df.empty:
        return print("No valid data to plot.")
    m, r = df["Month"].to_numpy(), df["Rainfall_mm"].to_numpy(dtype=float)
    mean = np.mean(r)
    above = [f"{mon} ({fmt(val)})" for mon, val in zip(m[r > mean], r[r > mean])]
    below = [f"{mon} ({fmt(val)})" for mon, val in zip(m[r < mean], r[r < mean])]
    print(f"Above average ({mean:.2f}): {' | '.join(above) if above else 'None'}")
    print(f"Below average: {' | '.join(below) if below else 'None'}")
    print("Bar chart 'Monthly Rainfall' displayed")
    plt.figure(figsize=(8, 4.5))
    plt.bar(m, r, color=["#d62728" if v > 200 else "#1f77b4" for v in r], edgecolor="black", alpha=0.85)
    plt.axhline(mean, color="green", linestyle="--", label=f"Mean ({mean:.2f} mm)")
    plt.axhline(200, color="red", linestyle=":", label="Heavy Threshold (200 mm)")
    finish_plot("Monthly Rainfall", axis="y")

def main():
    parts = __file__.replace("\\", "/").rsplit("/", 1)
    base = parts[0] if len(parts) > 1 and parts[0] else "."
    csv_path = f"{base}/rain.csv"
    last_text = read_text(csv_path)
    df = load_csv(csv_path) if last_text is not None else pd.DataFrame(columns=["Month", "Rainfall_mm"])
    print(f"Loaded: rain.csv ({len(df)} records)" if last_text is not None else "Default 'rain.csv' not found. Use option 4.")
    while True:
        print("\n1. Statistics  2. Plot rainfall trend  3. Compare with average and plot  4. Open CSV  5. Exit")
        ch = input("Enter option (1-5): ").strip()
        cur_text = read_text(csv_path)
        if cur_text is not None and cur_text != last_text:
            df, last_text = load_csv(csv_path), cur_text
        if ch == "1": show_stats(df)
        elif ch == "2": plot_trend(df)
        elif ch == "3": compare_plot(df)
        elif ch == "4":
            raw = input("Enter CSV filename or full path: ").strip().strip('"').strip("'")
            is_abs = raw.startswith(("/", "\\")) or (len(raw) > 1 and raw[1] == ":")
            p = raw if is_abs else f"{base}/{raw}"
            if not raw: print("Kept current file.")
            elif not p.lower().endswith(".csv"): print("Error: Please select a .csv file.")
            elif read_text(p) is None: print(f"Error: File not found: {p}")
            else: csv_path, last_text, df = p, read_text(p), load_csv(p); print(f"Active CSV: {p} ({len(df)} records)")
        elif ch == "5": print("Exiting Rainfall Data Analyzer."); break
        else: print("Invalid option. Enter 1 to 5.")

if __name__ == "__main__":
    main()

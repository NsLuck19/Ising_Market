"""
Fit an exponential-kernel Hawkes process to real Binance trade data, hour by hour.

For each date: download one day of aggTrades, collapse tied timestamps (one order
sweeping several price levels = one event), split the day into 1-hour windows,
fit the Hawkes model in each window with fit_hawkes() from hawkes.py, and check
each fit with the time-rescaling Kolmogorov-Smirnov test.

Outputs (in the current folder):
    hourly_fits.csv          one row per (date, hour): events, mu, alpha, beta, n, KS p-value
    fig3_<date>_hourly.png   activity per minute and the hourly branching ratio for one day
    fig4_compare_days.png    hourly branching ratio for all dates side by side

Usage (hawkes.py must be in the same folder):
    python fit_crypto_hawkes.py 2026-09-01 2025-10-10
    python fit_crypto_hawkes.py 2026-09-01 2025-10-10 --symbol ETHUSDT
"""
import argparse
import io
import urllib.request
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hawkes import fit_hawkes, ks_test, TEXTWIDTH, FIG_STYLE

plt.rcParams.update(FIG_STYLE)

WINDOW = 3600.0  # seconds per fitting window


def load_day(symbol, date):
    """Event times in seconds since midnight UTC, with tied timestamps collapsed."""
    url = (f"https://data.binance.vision/data/spot/daily/aggTrades/"
           f"{symbol}/{symbol}-aggTrades-{date}.zip")
    print(f"Downloading {url}")
    raw = urllib.request.urlopen(url).read()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        df = pd.read_csv(z.open(z.namelist()[0]), header=None)
    if not str(df.iloc[0, 0]).isdigit():              # drop a header row if present
        df = df.iloc[1:]
    t = np.unique(pd.to_numeric(df[5]).to_numpy(dtype=np.int64))   # collapse ties
    scale = 1e6 if t[0] > 1e14 else 1e3                # microseconds or milliseconds
    midnight = pd.Timestamp(date, tz="UTC").value / 1e9
    return t / scale - midnight


def fit_day(times, date):
    rows = []
    for h in range(24):
        w = times[(times >= h * WINDOW) & (times < (h + 1) * WINDOW)] - h * WINDOW
        if len(w) < 100:
            continue
        f = fit_hawkes(w, WINDOW, x0=(0.5 * len(w) / WINDOW, 0.5, 1.0))
        rows.append({"date": date, "hour": h, "events": len(w), "mu": f["mu"],
                     "alpha": f["alpha"], "beta": f["beta"], "n": f["n"],
                     "ks_p": ks_test(f, w), "converged": f["success"]})
        print(f"  {date} {h:02d}:00  N = {len(w):6d}  n = {f['n']:.3f}  "
              f"beta = {f['beta']:.2f}/s  KS p = {rows[-1]['ks_p']:.3g}")
    return pd.DataFrame(rows)


def plot_day(times, fits, date, symbol):
    per_min = np.bincount((times // 60).astype(int), minlength=1440)[:1440]
    fig, ax = plt.subplots(2, 1, figsize=(TEXTWIDTH, 3.6), sharex=True)  # \linewidth
    ax[0].plot(np.arange(1440) / 60, per_min, lw=0.5)
    ax[0].set(ylabel="events per minute", title=f"{symbol}, {date} (tied timestamps collapsed)")
    ok = fits["ks_p"] > 0.05
    ax[1].plot(fits["hour"] + 0.5, fits["n"], "-", color="0.6", lw=0.8)
    ax[1].scatter(fits["hour"][ok] + 0.5, fits["n"][ok], color="C0", label="KS test passed", zorder=3)
    ax[1].scatter(fits["hour"][~ok] + 0.5, fits["n"][~ok], color="C3", marker="x",
                  label="KS test failed (p < 0.05)", zorder=3)
    ax[1].axhline(1, color="k", ls="--", lw=0.8)
    ax[1].set(xlabel="hour of day (UTC)", ylabel="branching ratio n", ylim=(0, 1.05), xlim=(0, 24))
    ax[1].legend(loc="lower right")
    plt.tight_layout()
    out = f"fig3_{date}_hourly.png"
    plt.savefig(out)
    print(f"Saved {out}")


def plot_compare(all_fits, symbol):
    fig, ax = plt.subplots(figsize=(TEXTWIDTH, 2.8))  # \linewidth
    for i, (date, f) in enumerate(all_fits.groupby("date", sort=False)):
        ax.plot(f["hour"] + 0.5, f["n"], "o-", ms=4, lw=1, color=f"C{i}",
                label=f"{date} (median n = {f['n'].median():.2f})")
    ax.axhline(1, color="k", ls="--", lw=0.8)
    ax.set(xlabel="hour of day (UTC)", ylabel="branching ratio n", ylim=(0, 1.05), xlim=(0, 24),
           title=f"{symbol}: hourly branching ratio, exponential kernel")
    ax.legend()
    plt.tight_layout()
    plt.savefig("fig4_compare_days.png")
    print("Saved fig4_compare_days.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dates", nargs="*", default=["2026-09-01", "2025-10-10"],
                    help="dates as YYYY-MM-DD (default: a calm day and the 10 Oct 2025 crash)")
    ap.add_argument("--symbol", default="BTCUSDT")
    args = ap.parse_args()

    all_fits = []
    for date in args.dates:
        times = load_day(args.symbol, date)
        print(f"{date}: {len(times):,} events after collapsing ties")
        fits = fit_day(times, date)
        plot_day(times, fits, date, args.symbol)
        all_fits.append(fits)
    all_fits = pd.concat(all_fits, ignore_index=True)
    all_fits.to_csv("hourly_fits.csv", index=False)
    print("\nSummary by day:")
    print(all_fits.groupby("date", sort=False).agg(
        events=("events", "sum"), n_median=("n", "median"), n_min=("n", "min"),
        n_max=("n", "max"), beta_median=("beta", "median"),
        ks_pass_frac=("ks_p", lambda p: (p > 0.05).mean())).round(3))
    if len(args.dates) > 1:
        plot_compare(all_fits, args.symbol)
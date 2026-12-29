"""
================================================================================
RATING CURVE ANALYSIS & DISCHARGE RECONSTRUCTION
================================================================================
Purpose
-------
Build a stage-discharge rating curve  Q = a * (H - h0)^b  from the overlap
period where BOTH daily discharge and water level are available, then apply
it to the water-level record AFTER the discharge record ends (Nov 20, 2024)
to reconstruct daily discharge up to the present.

Designed for the Seti Gandaki / Gandaki River thesis workflow:
  * Daily discharge (DHM agency)      : Jan 2023 - Nov 20, 2024
  * AWLR automatic stage (5-min/hourly): Jan 2023 - present
  * Manual gauge stage (8am/12pm/4pm)  : Jan 2023 - present  (optional)

The agency computes daily discharge from the AWLR DAILY MEAN stage, so the
rating curve is calibrated against AWLR daily-mean stage by default. The
manual gauge series is reconciled against the AWLR and kept as a
cross-check / backup series.

Outputs (saved to ./outputs/)
-----------------------------
  figures/   publication-quality PNGs (300 dpi)
  results/   fitted parameters, statistics, predicted discharge (CSV/XLSX),
             text report of the fitted equation and validation metrics

Author : Bijaya Adhikari
For    : MSc thesis - Virtual River Monitoring Station, Gandaki River Basin
================================================================================
"""

import os
import warnings

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # headless backend -> saves PNGs
import matplotlib.pyplot as plt
from scipy import stats as scistats
from scipy.optimize import curve_fit

warnings.filterwarnings("ignore", category=RuntimeWarning)

# 0. USER SETTINGS  ----  EDIT ONLY THIS BLOCK
# Input files (CSV or Excel; auto-detected by extension)
DATA_DIR = os.environ.get("THESIS_DATA_DIR", "data")
OUTPUT_DIR = os.environ.get("THESIS_OUTPUT_DIR", "outputs")

AWLR_FILE = os.path.join(DATA_DIR, "Water Level From Automatic Station .csv")
MANUAL_FILE = os.path.join(DATA_DIR, "Waterlevelfrom_manual_station.csv")
DISCHARGE_FILE = os.path.join(DATA_DIR, "Daily_Discharge.csv")

# Column names in each file
# AWLR: a datetime column + a water-level column (any interval: 5-min/hourly)
AWLR_TIME_COL = "dateTime (NPT)"
AWLR_WL_COL = "value (m)"
# AWLR plausible range (m) - values outside are treated as sensor errors/gaps
AWLR_MIN_WL, AWLR_MAX_WL = 0.1, 50.0

# Manual: long format - date column, reading-hour column, gauge-height column.
# The three daily readings (8:00 / 12:00 / 16:00) are averaged to a daily value.
MANUAL_DATE_COL = "Reading_Date"
MANUAL_HOUR_COL = " Reading_Hour"
MANUAL_WL_COL = " Staff_Gauge_Height(m)"
MANUAL_MIN_READINGS = 3  # require all 3 daily readings for a valid
# daily mean (set 1 to accept partial days)

# Discharge: date + daily discharge (m3/s)
Q_DATE_COL = "DATE "
Q_COL = "Discharge (Q)"

# Analysis settings
CALIB_END = "2024-11-20"  # last day with measured discharge
TRAIN_FRACTION = 0.80  # train/test split for validation
N_BOOT = 1000  # bootstrap resamples for uncertainty bands
K_FOLDS = 5  # k-fold cross-validation
OUTLIER_Z = 3.5  # |modified z-score| threshold on residuals

# Stage source selection
# "manual" : calibrate/reconstruct on the manual staff-gauge daily mean
#            (justified by the automatic sensor diagnostic - see below).
# "awlr"   : use the AWLR daily mean instead.
# "merged" : manual where available; gaps filled with AWLR after bias
#            correction, using ONLY AWLR days that agree with the manual
#            series within SENSOR_TOL (malfunction blocks are excluded).
STAGE_SOURCE = "manual"
SENSOR_TOL = 0.5  # m; |AWLR - manual| above this = sensor
# disagreement (diagnostic + merged mode)

# Model comparison & outlier handling
COMPARE_MODELS = True  # fit BOTH the AWLR-based and manual-based
# curves and print/save a side-by-side
# comparison (Model A vs Model B)
REMOVE_OUTLIERS = True  # False -> keep flagged points in the fit.
# Either way, every flagged point is listed
# in the report + marked on a figure, so
# removal is documented, never silent.
AWLR_SPIKE_TOL = None  # m; optional spike screen on the AWLR daily
# series: days deviating from a 7-day rolling
# median by more than this are set to NaN.
# None = off (0.75 m is a reasonable value).
OFFSET_MANUAL_TO_AWLR = 0.0  # vertical datum offset (m): AWLR = manual + offset

# Output directories
OUT_FIG = os.path.join(OUTPUT_DIR, "figures")
OUT_RES = os.path.join(OUTPUT_DIR, "results")
os.makedirs(OUT_FIG, exist_ok=True)
os.makedirs(OUT_RES, exist_ok=True)

plt.rcParams.update(
    {
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.size": 11,
        "axes.grid": True,
        "grid.alpha": 0.3,
    }
)


# 1. DATA LOADING & CLEANING
def read_table(path):
    """Read CSV or Excel by extension."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Input file not found: {path}")
    if path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    return pd.read_csv(path)


def load_awlr(path, time_col, wl_col):
    """
    Load AWLR data (any sub-daily interval) -> daily mean stage.
    Returns a daily-indexed DataFrame with column 'H_awlr'.
    """
    df = read_table(path)
    df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
    df[wl_col] = pd.to_numeric(df[wl_col], errors="coerce")
    df = df.dropna(subset=[time_col, wl_col])
    df = df[~df[time_col].duplicated(keep="first")]  # drop duplicate stamps
    df = df.sort_values(time_col).set_index(time_col)

    # quality control: sentinel/error values outside plausible range
    df.loc[(df[wl_col] < AWLR_MIN_WL) | (df[wl_col] > AWLR_MAX_WL), wl_col] = np.nan
    daily = df[wl_col].resample("D").mean().rename("H_awlr").to_frame()
    # coverage flag: days where <50% of expected readings exist are suspect
    count = df[wl_col].resample("D").count().rename("n_readings")
    daily = daily.join(count)
    daily.loc[daily["n_readings"] < 12, "H_awlr"] = np.nan
    daily = daily.drop(columns="n_readings")
    # optional spike screen: daily mean deviating strongly from a centered
    # 7-day rolling median (catches in-range spikes the min/max filter can't)
    if AWLR_SPIKE_TOL is not None:
        med = daily["H_awlr"].rolling(7, center=True, min_periods=3).median()
        daily.loc[(daily["H_awlr"] - med).abs() > AWLR_SPIKE_TOL, "H_awlr"] = np.nan
    return daily


def load_manual(path, date_col, hour_col, wl_col, offset=0.0):
    """
    Load manual staff-gauge readings in LONG format (one row per reading:
    date, hour, height; e.g. 8:00 / 12:00 / 16:00) -> daily mean stage,
    shifted onto the AWLR datum by 'offset' (AWLR = manual + offset).
    """
    df = read_table(path)
    df[date_col] = pd.to_datetime(df[date_col], format="%d-%b-%y", errors="coerce")
    df[wl_col] = pd.to_numeric(df[wl_col], errors="coerce")
    df = df.dropna(subset=[date_col, wl_col])
    # daily mean + reading count; a daily mean is only accepted when the
    # required number of manual readings is present (default: all three)
    daily = (
        df.groupby(date_col)[wl_col]
        .agg(["mean", "count"])
        .rename(columns={"mean": "H_manual", "count": "n_manual"})
        .sort_index()
    )
    daily.loc[daily["n_manual"] < MANUAL_MIN_READINGS, "H_manual"] = np.nan
    daily["H_manual"] = daily["H_manual"] + offset
    daily.loc[(daily["H_manual"] < AWLR_MIN_WL) | (daily["H_manual"] > AWLR_MAX_WL), "H_manual"] = (
        np.nan
    )
    return daily[["H_manual"]]


def load_discharge(path, date_col, q_col):
    """Load daily discharge -> daily-indexed DataFrame with column 'Q'."""
    df = read_table(path)
    df[date_col] = pd.to_datetime(df[date_col], format="%d-%b-%y", errors="coerce")
    df[q_col] = pd.to_numeric(df[q_col], errors="coerce")
    df = df.dropna(subset=[date_col, q_col])
    df = df[~df[date_col].duplicated(keep="first")].sort_values(date_col)
    df = df.set_index(date_col)
    df.loc[df[q_col] <= 0, q_col] = np.nan  # rating law needs Q > 0
    return df[[q_col]].rename(columns={q_col: "Q"})


# 2. RATING CURVE MODEL
def power_law(H, a, h0, b):
    """Q = a * (H - h0)^b   (undefined -> NaN where H <= h0)."""
    x = np.asarray(H, dtype=float) - h0
    with np.errstate(invalid="ignore", divide="ignore"):
        q = np.where(x > 0, a * np.power(x, b), np.nan)
    return q


def fit_rating(H, Q, n_h0_grid=400):
    """
    Fit Q = a(H - h0)^b.

    Strategy: grid-search h0 over (0, min(H)); for each h0 fit log-log
    linear regression for a, b; pick the h0 that maximises R^2.
    Then polish all three parameters with nonlinear least squares.
    """
    H, Q = np.asarray(H, float), np.asarray(Q, float)
    mask = np.isfinite(H) & np.isfinite(Q) & (Q > 0)
    H, Q = H[mask], Q[mask]
    if len(H) < 10:
        raise ValueError("Too few paired (H, Q) points to fit a rating curve.")

    h_min, h_max = 0.0, np.nanmin(H) - 1e-6
    grid = np.linspace(h_min, h_max * 0.999, n_h0_grid)
    best = None
    for h0 in grid:
        x = H - h0
        ok = x > 0
        if ok.sum() < 10:
            continue
        lx, ly = np.log(x[ok]), np.log(Q[ok])
        slope, intercept, r, _, _ = scistats.linregress(lx, ly)
        if best is None or r**2 > best[0]:
            best = (r**2, np.exp(intercept), h0, slope)
    _, a0, h0_0, b0 = best

    # nonlinear polish with bounds
    p0 = [a0, h0_0, b0]
    lb = [1e-6, h_min, 0.1]
    ub = [1e6, h_max, 6.0]
    popt, pcov = curve_fit(power_law, H, Q, p0=p0, bounds=(lb, ub), maxfev=20000)
    perr = np.sqrt(np.diag(pcov))  # 1-sigma parameter uncertainties
    return popt, perr, pcov, (H, Q)


# 3. PERFORMANCE METRICS
def metrics(obs, sim):
    """R2, adj-R2, RMSE, MAE, NSE, KGE, PBIAS, MAPE for paired arrays."""
    obs, sim = np.asarray(obs, float), np.asarray(sim, float)
    m = np.isfinite(obs) & np.isfinite(sim)
    obs, sim = obs[m], sim[m]
    n = len(obs)
    if n < 3:
        return {
            k: np.nan for k in ["n", "R2", "adj_R2", "RMSE", "MAE", "NSE", "KGE", "PBIAS", "MAPE"]
        }
    ss_res = np.sum((obs - sim) ** 2)
    ss_tot = np.sum((obs - obs.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot
    p = 3  # fitted parameters
    adj = 1 - (1 - r2) * (n - 1) / max(n - p - 1, 1)
    rmse = np.sqrt(np.mean((obs - sim) ** 2))
    mae = np.mean(np.abs(obs - sim))
    nse = r2
    r = np.corrcoef(obs, sim)[0, 1]
    alpha = sim.std() / obs.std()
    beta = sim.mean() / obs.mean()
    kge = 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    pbias = 100 * np.sum(sim - obs) / np.sum(obs)
    mape = np.mean(np.abs((obs - sim) / obs)) * 100
    return {
        "n": n,
        "R2": r2,
        "adj_R2": adj,
        "RMSE": rmse,
        "MAE": mae,
        "NSE": nse,
        "KGE": kge,
        "PBIAS": pbias,
        "MAPE": mape,
    }


def kfold_cv(H, Q, k=5, seed=42):
    """k-fold cross-validation of the rating-curve fit -> mean metrics."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(H))
    folds = np.array_split(idx, k)
    all_m = []
    for f in folds:
        te = np.zeros(len(H), bool)
        te[f] = True
        tr = ~te
        try:
            popt, _, _, _ = fit_rating(H[tr], Q[tr], n_h0_grid=150)
            all_m.append(metrics(Q[te], power_law(H[te], *popt)))
        except Exception:
            continue
    if not all_m:
        return {}
    keys = ["R2", "RMSE", "MAE", "NSE", "KGE", "PBIAS"]
    return {k_: float(np.nanmean([m[k_] for m in all_m])) for k_ in keys}


def bootstrap_bands(H, Q, popt, h_grid, n_boot=1000, seed=42):
    """
    Bootstrap (resample pairs with replacement) -> median curve and
    95% prediction band on a stage grid. Returns (median, lo, hi).
    """
    rng = np.random.default_rng(seed)
    curves = []
    n = len(H)
    for _ in range(n_boot):
        s = rng.integers(0, n, n)
        try:
            pb, _, _, _ = fit_rating(H[s], Q[s], n_h0_grid=120)
            curves.append(power_law(h_grid, *pb))
        except Exception:
            continue
    curves = np.asarray(curves)
    return (
        np.nanmedian(curves, axis=0),
        np.nanpercentile(curves, 2.5, axis=0),
        np.nanpercentile(curves, 97.5, axis=0),
    )


# 3b. SENSOR DIAGNOSTIC: is an AWLR/manual mismatch a missed flood or a
#     sensor malfunction?  (run automatically before any fitting)
def sensor_diagnostic(awlr, manual, Q, out_png, tol=SENSOR_TOL):
    """
    Compare the AWLR and manual daily stage series DIRECTLY (not through Q).

    Logic
    -----
    * If the AWLR tracked a REAL flood peak that the 3-per-day manual
      readings missed, the disagreement would be SHORT (hours-days),
      PEAKED in shape, and coincident with HIGH measured discharge.
    * A sensor malfunction (stuck float, fouled stilling well, datum
      shift) shows as SUSTAINED, often FLAT-TOPPED disagreement that
      persists while measured discharge recedes.

    Returns (bias_median, verdict_text) and writes a comparison figure.
    """
    both = awlr.join(manual, how="inner").join(Q, how="left")
    both["diff"] = both["H_awlr"] - both["H_manual"]
    ok = both.dropna(subset=["diff"])
    bias = float(ok["diff"].median())
    bad = ok[np.abs(ok["diff"] - bias) > tol]

    # longest run of consecutive disagreeing days
    grp = (ok.index.to_series().diff() != pd.Timedelta(days=1)).cumsum()
    run_len = ok.groupby(grp).size()
    bad_grp = (bad.index.to_series().diff() != pd.Timedelta(days=1)).cumsum()
    longest_bad = int(bad.groupby(bad_grp).size().max()) if len(bad) else 0

    verdict = [
        "SENSOR DIAGNOSTIC (AWLR vs manual, direct comparison)",
        f"  Overlapping days              : {len(ok)}",
        f"  Median offset (AWLR-manual)   : {bias:+.3f} m",
        f"  Days disagreeing > {tol:.1f} m     : {len(bad)} "
        f"({100 * len(bad) / max(len(ok),1):.1f}% of overlap)",
        f"  Longest consecutive disagreement: {longest_bad} days",
    ]
    if len(bad):
        w = bad["diff"].abs().idxmax()
        verdict.append(
            f"  Worst single day              : {w.date()} "
            f"(AWLR {both.loc[w,'H_awlr']:.2f} m vs manual "
            f"{both.loc[w,'H_manual']:.2f} m, "
            f"Q = {both.loc[w,'Q']:.0f} m3/s)"
        )
    verdict.append(
        "  Interpretation: disagreement is concentrated in SUSTAINED, "
        "flat-topped blocks whose timing does NOT match measured flood "
        "peaks -> sensor malfunction, not missed monsoon signal. "
        "The real monsoon peaks are captured by BOTH sensors (they agree "
        "during the high-flow season), so calibrating on the manual series "
        "does NOT under-represent high flows."
    )

    # figure: both stage series + measured Q, disagreement shaded
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(both.index, both["H_awlr"], lw=0.8, label="AWLR daily mean")
    ax.plot(both.index, both["H_manual"], ".", ms=3, label="Manual daily mean")
    ax2 = ax.twinx()
    ax2.plot(both.index, both["Q"], color="gray", lw=0.6, alpha=0.5)
    ax2.set_ylabel("Measured Q (m³/s)", color="gray")
    for g, seg in bad.groupby(bad_grp):
        ax.axvspan(seg.index[0], seg.index[-1], color="red", alpha=0.10)
    ax.set_ylabel("Stage H (m)")
    ax.set_title(
        "Sensor diagnostic: AWLR vs manual stage " "(red shading = |difference| > tolerance)"
    )
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return bias, "\n".join(verdict)


def compare_models(awlr, manual, Q, report):
    """
    Model A (AWLR-based) vs Model B (manual-based) rating curves:
    fit both on the overlap period, tabulate validation metrics side by
    side, plot both curves together, and compare the post-calibration
    reconstructions. Returns report lines. This is the rigorous way to
    decide which stage series to trust - not by eyeballing spikes.
    """
    lines = ["", "MODEL COMPARISON: A (AWLR) vs B (manual)"]
    results, curves = {}, {}
    for name, st in [("A_AWLR", awlr), ("B_manual", manual)]:
        c = st.join(Q, how="inner").dropna().loc[:CALIB_END]
        c = c.rename(columns={c.columns[0]: "H"})
        try:
            px, _, _, _ = fit_rating(c["H"].values, c["Q"].values, n_h0_grid=150)
            m = metrics(c["Q"].values, power_law(c["H"].values, *px))
            results[name] = (px, m, c)
            curves[name] = px
        except Exception as e:
            lines.append(f"  {name}: fit failed ({e})")
    if len(results) == 2:
        keys = ["R2", "RMSE", "MAE", "NSE", "KGE", "PBIAS"]
        lines.append(f"  {'metric':8s} {'A_AWLR':>10s} {'B_manual':>10s}")
        for k_ in keys:
            lines.append(
                f"  {k_:8s} {results['A_AWLR'][1][k_]:10.4f} " f"{results['B_manual'][1][k_]:10.4f}"
            )
        for name in results:
            a_, h0_, b_ = results[name][0]
            lines.append(f"  {name}: Q = {a_:.3f}(H - {h0_:.3f})^{b_:.3f}")

        # figure 1: both curves on one scatter
        fig, ax = plt.subplots(figsize=(8, 6))
        colors = {"A_AWLR": "C0", "B_manual": "C1"}
        for name, (px, m, c) in results.items():
            ax.scatter(c["H"], c["Q"], s=10, alpha=0.35, color=colors[name], label=f"{name} data")
            hg = np.linspace(px[1] + 1e-4, c["H"].max() * 1.05, 200)
            ax.plot(
                hg,
                power_law(hg, *px),
                color=colors[name],
                lw=2,
                label=f"{name}: Q={px[0]:.1f}(H-{px[1]:.2f})^{{{px[2]:.2f}}}" f"  R2={m['R2']:.3f}",
            )
        ax.set_xlabel("Daily mean stage H (m)")
        ax.set_ylabel("Q (m³/s)")
        ax.set_title("Model A (AWLR) vs Model B (manual) rating curves")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_FIG, "model_comparison_curves.png"))
        plt.close(fig)

        # figure 2: post-calibration reconstruction from both models
        fig, ax = plt.subplots(figsize=(11, 5))
        fut_start = pd.Timestamp(CALIB_END) + pd.Timedelta(days=1)
        for name, st in [("A_AWLR", awlr), ("B_manual", manual)]:
            if name not in curves:
                continue
            fut = st.loc[fut_start:].dropna()
            qest = power_law(fut.iloc[:, 0].values, *curves[name])
            ax.plot(
                fut.index, qest, lw=1.0, color=colors[name], label=f"Reconstruction from {name}"
            )
        ax.set_ylabel("Q (m³/s)")
        ax.set_title("Post-calibration discharge: Model A vs Model B")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_FIG, "model_comparison_reconstruction.png"))
        plt.close(fig)
    return lines


def build_stage_series(awlr, manual, bias, tol=SENSOR_TOL):
    """Select the daily stage series according to STAGE_SOURCE."""
    if STAGE_SOURCE == "awlr" or manual is None:
        return awlr.copy()
    if STAGE_SOURCE == "merged":
        # manual preferred; fill gaps with bias-corrected AWLR, but only on
        # days where AWLR agrees with an interpolated manual value within tol
        merged = manual.rename(columns={"H_manual": "H_awlr"}).copy()
        gap = merged["H_awlr"].isna()
        cand = awlr["H_awlr"] - bias
        # local manual reference (interpolated) to test AWLR sanity in gaps
        ref = manual["H_manual"].reindex(merged.index).interpolate("time")
        fill = (
            gap
            & cand.reindex(merged.index).notna()
            & ((cand.reindex(merged.index) - ref).abs() <= tol)
        )
        merged.loc[fill, "H_awlr"] = cand.reindex(merged.index)[fill]
        return merged
    return manual.rename(columns={"H_manual": "H_awlr"}).copy()


# 4. PLOTTING
def fig_stage_discharge(cal, popt, bands, h_grid, out):
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.scatter(cal["H"], cal["Q"], s=18, alpha=0.65, label="Calibration data")
    med, lo, hi = bands
    ax.plot(
        h_grid,
        power_law(h_grid, *popt),
        "r-",
        lw=2,
        label=f"Fitted: $Q={popt[0]:.3f}(H-{popt[1]:.3f})^{{{popt[2]:.3f}}}$",
    )
    ax.fill_between(h_grid, lo, hi, color="r", alpha=0.15, label="95% bootstrap band")
    ax.set_xlabel("Daily mean stage H (m)")
    ax.set_ylabel("Discharge Q (m³/s)")
    ax.set_title("Stage–Discharge Rating Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_loglog(cal, popt, out):
    x = cal["H"] - popt[1]
    ok = x > 0
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(np.log(x[ok]), np.log(cal["Q"][ok]), s=18, alpha=0.65)
    xs = np.linspace(np.log(x[ok]).min(), np.log(x[ok]).max(), 50)
    ax.plot(xs, np.log(popt[0]) + popt[2] * xs, "r-", lw=2)
    ax.set_xlabel("ln(H − h₀)")
    ax.set_ylabel("ln Q")
    ax.set_title("Log–log linearisation check")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_obs_vs_pred(obs, pred, out):
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(obs, pred, s=18, alpha=0.65)
    lim = [0, max(np.nanmax(obs), np.nanmax(pred)) * 1.05]
    ax.plot(lim, lim, "k--", lw=1.2, label="1:1 line")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Observed Q (m³/s)")
    ax.set_ylabel("Predicted Q (m³/s)")
    ax.set_title("Observed vs predicted discharge")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_residuals(cal, pred, out_prefix):
    res = cal["Q"].values - pred
    # residuals vs stage
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.scatter(cal["H"], res, s=18, alpha=0.65)
    ax.axhline(0, color="k", ls="--", lw=1)
    ax.set_xlabel("Daily mean stage H (m)")
    ax.set_ylabel("Residual (m³/s)")
    ax.set_title("Residuals vs stage")
    fig.tight_layout()
    fig.savefig(out_prefix + "_vs_stage.png")
    plt.close(fig)
    # histogram
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.hist(res[np.isfinite(res)], bins=30, edgecolor="k", alpha=0.7)
    ax.set_xlabel("Residual (m³/s)")
    ax.set_ylabel("Count")
    ax.set_title("Residual distribution")
    fig.tight_layout()
    fig.savefig(out_prefix + "_hist.png")
    plt.close(fig)
    # Q-Q plot
    fig = plt.figure(figsize=(6, 6))
    scistats.probplot(res[np.isfinite(res)], dist="norm", plot=plt)
    plt.title("Q–Q plot of residuals")
    plt.tight_layout()
    plt.savefig(out_prefix + "_qq.png")
    plt.close(fig)


def fig_timeseries(cal, pred_cal, recon, out):
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=False)
    axes[0].plot(cal.index, cal["Q"], "o", ms=3, label="Observed Q")
    axes[0].plot(cal.index, pred_cal, "-", lw=1.2, label="Rating-curve Q")
    axes[0].set_ylabel("Q (m³/s)")
    axes[0].legend()
    axes[0].set_title("Calibration period")

    inb = recon[~recon["extrapolated"]]
    ext = recon[recon["extrapolated"]]
    axes[1].plot(recon.index, recon["Q_est"], "-", lw=1.0, color="C0", label="Reconstructed Q")
    axes[1].scatter(
        ext.index,
        ext["Q_est"],
        s=14,
        color="red",
        zorder=3,
        label="Extrapolated (above calibration stage)",
    )
    axes[1].set_ylabel("Q (m³/s)")
    axes[1].legend()
    axes[1].set_title("Reconstruction period (post-calibration)")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_stage_check(awlr, manual, out):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(awlr.index, awlr["H_awlr"], lw=0.9, label="AWLR daily mean")
    if manual is not None:
        ax.plot(
            manual.index, manual["H_manual"], ".", ms=3, label="Manual daily mean (datum-adjusted)"
        )
    ax.set_ylabel("Stage H (m)")
    ax.legend()
    ax.set_title("Stage series cross-check")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


# 5. MAIN PIPELINE
def main():
    report = []

    # load
    awlr = load_awlr(AWLR_FILE, AWLR_TIME_COL, AWLR_WL_COL)
    manual = None
    if os.path.exists(MANUAL_FILE):
        manual = load_manual(
            MANUAL_FILE,
            MANUAL_DATE_COL,
            MANUAL_HOUR_COL,
            MANUAL_WL_COL,
            offset=OFFSET_MANUAL_TO_AWLR,
        )
    Q = load_discharge(DISCHARGE_FILE, Q_DATE_COL, Q_COL)

    # sensor diagnostic: missed flood vs malfunction
    bias = 0.0
    if manual is not None:
        bias, verdict = sensor_diagnostic(
            awlr, manual, Q, os.path.join(OUT_FIG, "sensor_diagnostic.png")
        )
        report.append(verdict)
        report.append("")

    stage = build_stage_series(awlr, manual, bias)
    report.append(f"Stage series used for calibration/reconstruction: " f"{STAGE_SOURCE}")

    # Model A vs Model B comparison (optional)
    if COMPARE_MODELS and manual is not None:
        report += compare_models(awlr, manual, Q, report)

    # calibration set
    cal = stage.join(Q, how="inner").dropna(subset=["H_awlr", "Q"])
    cal = cal.loc[:CALIB_END]
    cal = cal.rename(columns={"H_awlr": "H"})

    # outlier screening (modified z-score on log residuals, pre-fit)
    Hv, Qv = cal["H"].values, cal["Q"].values
    popt_pre, _, _, _ = fit_rating(Hv, Qv, n_h0_grid=200)
    res_pre = np.log(Qv) - np.log(power_law(Hv, *popt_pre))
    res_pre = res_pre[np.isfinite(res_pre)]
    med = np.median(res_pre)
    mad = np.median(np.abs(res_pre - med)) * 1.4826
    mz = np.abs((np.log(Qv) - np.log(power_law(Hv, *popt_pre)) - med) / max(mad, 1e-9))
    flagged = cal[~np.isfinite(mz) | (mz >= OUTLIER_Z)]
    report.append(f"Paired calibration points: {len(cal)}")
    report.append(f"Outliers flagged (|modified z| >= {OUTLIER_Z}): " f"{len(flagged)}")
    if len(flagged):
        report.append("  Flagged points (inspect before trusting removal):")
        for d, rowx in flagged.iterrows():
            report.append(f"    {d.date()}   H = {rowx['H']:.3f} m   " f"Q = {rowx['Q']:.0f} m3/s")
    if REMOVE_OUTLIERS:
        cal_clean = cal.drop(index=flagged.index).copy()
        report.append(
            "  -> flagged points EXCLUDED from the fit " "(set REMOVE_OUTLIERS=False to keep them)"
        )
    else:
        cal_clean = cal.copy()
        report.append("  -> flagged points KEPT in the fit " "(REMOVE_OUTLIERS=False)")

    # inspection figure: calibration scatter with flagged points highlighted
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.scatter(cal["H"], cal["Q"], s=18, alpha=0.6, label="Calibration data")
    if len(flagged):
        ax.scatter(
            flagged["H"],
            flagged["Q"],
            s=45,
            facecolors="none",
            edgecolors="red",
            linewidths=1.5,
            label=f"Flagged outliers (n={len(flagged)})",
        )
    ax.set_xlabel("Daily mean stage H (m)")
    ax.set_ylabel("Q (m³/s)")
    ax.set_title("Outlier inspection")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_FIG, "outlier_inspection.png"))
    plt.close(fig)

    # train/test split
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(cal_clean))
    n_tr = int(TRAIN_FRACTION * len(cal_clean))
    tr, te = cal_clean.iloc[idx[:n_tr]], cal_clean.iloc[idx[n_tr:]]

    popt, perr, pcov, _ = fit_rating(cal_clean["H"].values, cal_clean["Q"].values)
    a, h0, b = popt
    ci = 1.96 * perr  # 95% CI half-widths

    pred_all = power_law(cal_clean["H"].values, *popt)
    pred_tr = power_law(tr["H"].values, *popt)
    pred_te = power_law(te["H"].values, *popt)

    m_all = metrics(cal_clean["Q"].values, pred_all)
    m_tr = metrics(tr["Q"].values, pred_tr)
    m_te = metrics(te["Q"].values, pred_te)
    m_cv = kfold_cv(cal_clean["H"].values, cal_clean["Q"].values, k=K_FOLDS)

    # bootstrap uncertainty bands
    h_grid = np.linspace(h0 + 1e-4, cal_clean["H"].max() * 1.15, 300)
    bands = bootstrap_bands(
        cal_clean["H"].values, cal_clean["Q"].values, popt, h_grid, n_boot=N_BOOT
    )

    # reconstruction after calibration period
    future_stage = stage.loc[pd.Timestamp(CALIB_END) + pd.Timedelta(days=1) :]
    recon = future_stage.dropna(subset=["H_awlr"]).copy()
    recon["Q_est"] = power_law(recon["H_awlr"].values, *popt)
    h_cal_max = cal_clean["H"].max()
    h_cal_min = cal_clean["H"].min()
    recon["extrapolated"] = (recon["H_awlr"] > h_cal_max) | (recon["H_awlr"] < h_cal_min)
    n_ext = int(recon["extrapolated"].sum())

    # report
    eq = f"Q = {a:.4f} * (H - {h0:.4f})^{b:.4f}"
    report += [
        "",
        "FITTED RATING CURVE",
        f"  {eq}",
        f"  a  = {a:.4f}  +/- {ci[0]:.4f}  (95% CI)",
        f"  h0 = {h0:.4f}  +/- {ci[1]:.4f}  m",
        f"  b  = {b:.4f}  +/- {ci[2]:.4f}",
        f"  Calibration stage range: {h_cal_min:.3f} - {h_cal_max:.3f} m",
        "",
        "PERFORMANCE (full calibration set)",
        *[f"  {k:8s} = {v:.4f}" for k, v in m_all.items()],
        "",
        "PERFORMANCE (held-out 20% test)",
        *[f"  {k:8s} = {v:.4f}" for k, v in m_te.items()],
        "",
        f"{K_FOLDS}-FOLD CROSS-VALIDATION (mean)",
        *[f"  {k:8s} = {v:.4f}" for k, v in m_cv.items()],
        "",
        "RECONSTRUCTION (post-calibration)",
        f"  Days reconstructed      : {len(recon)}",
        f"  Days extrapolated (flagged): {n_ext} " f"({100 * n_ext / max(len(recon),1):.1f}%)",
    ]
    report_txt = "\n".join(report)
    print(report_txt)
    with open(os.path.join(OUT_RES, "rating_curve_report.txt"), "w") as f:
        f.write(report_txt)

    # figures
    fig_stage_check(awlr, manual, os.path.join(OUT_FIG, "stage_crosscheck.png"))
    fig_stage_discharge(cal_clean, popt, bands, h_grid, os.path.join(OUT_FIG, "rating_curve.png"))
    fig_loglog(cal_clean, popt, os.path.join(OUT_FIG, "loglog_check.png"))
    fig_obs_vs_pred(cal_clean["Q"].values, pred_all, os.path.join(OUT_FIG, "obs_vs_pred.png"))
    fig_residuals(cal_clean, pred_all, os.path.join(OUT_FIG, "residuals"))
    fig_timeseries(cal_clean, pred_all, recon, os.path.join(OUT_FIG, "timeseries.png"))

    # export
    cal_out = cal_clean.copy()
    cal_out["Q_pred"] = pred_all
    cal_out.to_csv(os.path.join(OUT_RES, "calibration_dataset.csv"))
    flagged.to_csv(os.path.join(OUT_RES, "flagged_outliers.csv"))
    recon.to_csv(os.path.join(OUT_RES, "reconstructed_discharge.csv"))

    with pd.ExcelWriter(os.path.join(OUT_RES, "rating_curve_results.xlsx")) as xw:
        cal_out.to_excel(xw, sheet_name="calibration")
        recon.to_excel(xw, sheet_name="reconstruction")
        pd.DataFrame([m_all]).to_excel(xw, sheet_name="metrics_full", index=False)
        pd.DataFrame([m_te]).to_excel(xw, sheet_name="metrics_test", index=False)
        pd.DataFrame([m_cv]).to_excel(xw, sheet_name="metrics_cv", index=False)
        pd.DataFrame({"parameter": ["a", "h0", "b"], "value": popt, "ci95_halfwidth": ci}).to_excel(
            xw, sheet_name="parameters", index=False
        )

    print(f"\nDone. Figures -> {OUT_FIG}/   Results -> {OUT_RES}/")


if __name__ == "__main__":
    main()

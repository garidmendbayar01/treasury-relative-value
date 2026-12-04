"""
ust_rv.py  --  U.S. Treasury relative-value project (2s10s + 10y fair value)
=============================================================================
Author: Garid Mendbayar

What it does (rerun any time to update to the latest FRED data):
  Step 1  Load DGS2, DGS10, DFF, T10YIE (daily) from FRED, clean & align, start 2003.
  Step 2  2s10s spread in bp; chart with recessions + inversions shaded.
  Step 3  Rolling z-score of 2s10s.
  Step 4  Rolling OLS fair value for the 10y: DGS10 ~ DFF + T10YIE.
          Residual (bp) and its z-score.  Positive = cheap, negative = rich.
  Output  charts/*.png  +  results.txt

Data source order for each series:
  1) a local file  data/<SERIES>.csv  (e.g. data/DGS10.csv) if it exists
  2) otherwise download from https://fred.stlouisfed.org/graph/fredgraph.csv?id=<SERIES>

Usage:   python ust_rv.py
Needs:   pandas, numpy, matplotlib, statsmodels  (pip install pandas numpy matplotlib statsmodels)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                    # draw to files, no window needed
import matplotlib.pyplot as plt

try:                                      # statsmodels is the intended tool;
    import statsmodels.api as sm          # numpy fallback only so the script
    HAVE_SM = True                        # still runs where it isn't installed
except ImportError:
    HAVE_SM = False

# ----------------------------------------------------------------------------
# CONFIG -- every modelling choice lives here so you can defend / change it
# ----------------------------------------------------------------------------
SERIES     = ["DGS2", "DGS10", "DFF", "T10YIE"]
START      = "2003-01-02"   # first day of T10YIE on FRED
Z_WINDOW   = 504            # ~2 years of trading days (252/yr) for the 2s10s z-score
FV_WINDOW  = 504            # ~2 years for the rolling fair-value regression
MAX_FILL   = 3              # max consecutive days we allow a value to be carried forward
DATA_DIR   = Path("data")
CHART_DIR  = Path("charts")
FRED_URL   = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"

# NBER-dated U.S. recessions inside our sample (peak month -> trough month).
# Source: NBER Business Cycle Dating Committee. Update if NBER dates a new one.
RECESSIONS = [("2007-12-01", "2009-06-30"),
              ("2020-02-01", "2020-04-30")]


# ============================================================================
# STEP 1 -- DATA
# ============================================================================
def load_series(sid: str) -> pd.Series:
    """Read one FRED series as a float Series indexed by date."""
    local = DATA_DIR / f"{sid}.csv"
    src = local if local.exists() else FRED_URL.format(sid)
    df = pd.read_csv(src, na_values=["."])          # older FRED files use "." for missing
    date_col = df.columns[0]                         # "observation_date" (new) or "DATE" (old)
    s = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    s.index = pd.to_datetime(df[date_col])
    s.name = sid
    print(f"  loaded {sid:7s} from {'local file' if src == local else 'FRED'}: "
          f"{s.index.min().date()} .. {s.index.max().date()}, {s.notna().sum()} values")
    return s


def build_panel() -> tuple[pd.DataFrame, dict]:
    raw = pd.concat([load_series(s) for s in SERIES], axis=1, sort=True).sort_index()
    raw = raw.loc[START:]

    # The Treasury curve defines our calendar: a "trading day" is a day with BOTH
    # a 2y and a 10y yield. That drops weekends (DFF is published 7 days a week)
    # and bond-market holidays (FRED leaves those blank).
    trading = raw.dropna(subset=["DGS2", "DGS10"]).copy()

    # DFF / T10YIE can occasionally be blank on a trading day (publication quirks).
    # Carry the last known value forward, but only for a few days so we never
    # invent a long stretch of data.
    filled = {c: int(trading[c].isna().sum()) for c in ["DFF", "T10YIE"]}
    trading[["DFF", "T10YIE"]] = trading[["DFF", "T10YIE"]].ffill(limit=MAX_FILL)
    clean = trading.dropna()

    info = {
        "start": clean.index.min().date(),
        "end": clean.index.max().date(),
        "n_obs": len(clean),
        "years": (clean.index.max() - clean.index.min()).days / 365.25,
        "calendar_days_dropped": len(raw) - len(trading),   # weekends + holidays
        "values_forward_filled": filled,
        "rows_dropped_after_fill": len(trading) - len(clean),
    }
    return clean, info


# ============================================================================
# STEP 2 & 3 -- 2s10s SPREAD AND ITS ROLLING Z-SCORE
# ============================================================================
def add_spread(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["s2s10s_bp"] = (df["DGS10"] - df["DGS2"]) * 100           # % -> basis points
    roll = df["s2s10s_bp"].rolling(Z_WINDOW)
    # z = (today - trailing mean) / trailing std.  The window INCLUDES today,
    # so the score only uses information available on that day (no look-ahead).
    df["s2s10s_z"] = (df["s2s10s_bp"] - roll.mean()) / roll.std()
    return df


def zscore_robustness(df: pd.DataFrame, horizon: int = 63) -> str:
    """Two honesty checks on the 2s10s z-score:
    (a) how much today's z depends on the window length;
    (b) did a low z (<= -1.5) historically lead to steepening over the next
        `horizon` trading days (~3 months)?  Overlapping windows -> treat as
        descriptive, not a formal test."""
    s = df["s2s10s_bp"]
    lines = ["  Window sensitivity (today's z):"]
    for w in (252, 504, 756, 1260):
        r = s.rolling(w)
        z = (s.iloc[-1] - r.mean().iloc[-1]) / r.std().iloc[-1]
        lines.append(f"    {w:5d}d (~{w/252:.0f}y): mean {r.mean().iloc[-1]:6.1f} bp, "
                     f"std {r.std().iloc[-1]:5.1f} bp, z {z:+.2f}")
    lines.append(f"  Full sample: mean {s.mean():.1f} bp, today's percentile "
                 f"{(s < s.iloc[-1]).mean()*100:.0f}%")
    fwd = s.shift(-horizon) - s
    low = df["s2s10s_z"] <= -1.5
    lines.append(f"  After z <= -1.5 ({low.sum()} days): next {horizon}d change mean "
                 f"{fwd[low].mean():+.1f} bp, steepened {(fwd[low] > 0).mean()*100:.0f}% of the time")
    lines.append(f"  All days (baseline): mean {fwd.mean():+.1f} bp, steepened "
                 f"{(fwd > 0).mean()*100:.0f}% of the time")
    return "\n".join(lines)


def inversion_periods(spread: pd.Series, min_days: int = 5):
    """Contiguous runs where 2s10s < 0 lasting at least min_days trading days."""
    inv = spread < 0
    groups = (inv != inv.shift()).cumsum()
    runs = []
    for _, block in spread[inv].groupby(groups[inv]):
        if len(block) >= min_days:
            runs.append((block.index[0], block.index[-1]))
    return runs


# ============================================================================
# STEP 4 -- FAIR-VALUE MODEL FOR THE 10-YEAR
# ============================================================================
def ols(y: np.ndarray, X: np.ndarray):
    """OLS coefficients and fitted values (X already includes a constant)."""
    if HAVE_SM:
        res = sm.OLS(y, X).fit()
        return res.params, res.fittedvalues
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta, X @ beta


def rolling_fair_value(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each day t: fit DGS10 = a + b*DFF + c*T10YIE on the trailing FV_WINDOW days
    ending at t, then fair value(t) = fitted value on day t.
    residual(t) = actual - fair value, in bp.
    residual z(t) = residual(t) / std of the residuals inside that same window.
    """
    y_all = df["DGS10"].to_numpy()
    X_all = np.column_stack([np.ones(len(df)), df["DFF"], df["T10YIE"]])
    out = np.full((len(df), 7), np.nan)       # fv, resid_bp, resid_z, a, b, c, R^2
    for t in range(FV_WINDOW - 1, len(df)):
        sl = slice(t - FV_WINDOW + 1, t + 1)
        beta, fitted = ols(y_all[sl], X_all[sl])
        resid_win = (y_all[sl] - fitted) * 100
        r2 = 1 - np.sum((y_all[sl] - fitted) ** 2) / np.sum((y_all[sl] - y_all[sl].mean()) ** 2)
        out[t] = [fitted[-1], resid_win[-1], resid_win[-1] / resid_win.std(ddof=1), *beta, r2]
    cols = ["fv_10y", "resid_bp", "resid_z", "a_const", "b_dff", "c_t10yie", "r2"]
    return df.join(pd.DataFrame(out, index=df.index, columns=cols))


def adf_tstat(x, lags: int = 5) -> float:
    """Augmented Dickey-Fuller t-stat (constant, fixed lags), written out by hand:
    regress dx_t on [1, x_{t-1}, dx_{t-1..t-lags}]; t-stat on x_{t-1}.
    5% critical value ~ -2.86 for a raw series. For residuals of a regression with
    2 regressors (Engle-Granger cointegration test) the 5% value is ~ -3.74."""
    x = np.asarray(x, dtype=float)
    dx = np.diff(x)
    n = len(dx) - lags
    Xm = np.column_stack([np.ones(n), x[lags:-1]] + [dx[lags - i:-i] for i in range(1, lags + 1)])
    Y = dx[lags:]
    b, *_ = np.linalg.lstsq(Xm, Y, rcond=None)
    e = Y - Xm @ b
    s2 = e @ e / (n - Xm.shape[1])
    return b[1] / np.sqrt(s2 * np.linalg.inv(Xm.T @ Xm)[1, 1])


def newey_west_se(X, e, maxlags: int = 20):
    """Newey-West (HAC) standard errors with Bartlett weights, by hand."""
    XtXi = np.linalg.inv(X.T @ X)
    Xe = X * e[:, None]
    S = Xe.T @ Xe
    for l in range(1, maxlags + 1):
        G = Xe[l:].T @ Xe[:-l]
        S += (1 - l / (maxlags + 1)) * (G + G.T)
    return np.sqrt(np.diag(XtXi @ S @ XtXi))


def full_sample_diagnostics(df: pd.DataFrame) -> str:
    """One full-sample regression, used only to TEACH the weaknesses
    (autocorrelation, nonstationarity). It is not the fair-value signal."""
    y = df["DGS10"].to_numpy()
    X = np.column_stack([np.ones(len(df)), df["DFF"], df["T10YIE"]])
    beta, fitted = ols(y, X)
    e = y - np.asarray(fitted)
    n, k = X.shape
    naive_se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * (e @ e) / (n - k))
    nw_se = newey_west_se(X, e)
    rho1 = np.corrcoef(e[:-1], e[1:])[0, 1]
    lines = [
        f"  coefs (const, DFF, T10YIE): {np.round(beta, 3)}   R^2: {1 - e.var() / y.var():.3f}",
        f"  naive t-stats:      {np.round(beta / naive_se, 1)}",
        f"  Newey-West t-stats: {np.round(beta / nw_se, 1)}   (20 lags; honest when errors are autocorrelated)",
        f"  Durbin-Watson: {np.sum(np.diff(e) ** 2) / np.sum(e ** 2):.3f}  (2 = none; near 0 = severe)",
        f"  lag-1 autocorr of residuals: {rho1:.3f}  -> half-life {np.log(0.5) / np.log(rho1):.0f} trading days",
        f"  ADF t-stats (5% crit ~ -2.86): DGS10 {adf_tstat(y):.2f}, DFF {adf_tstat(df['DFF']):.2f}, "
        f"T10YIE {adf_tstat(df['T10YIE']):.2f}, daily change in DGS10 {adf_tstat(np.diff(y)):.2f}",
        f"  Engle-Granger ADF on residuals: {adf_tstat(e):.2f}  (5% crit ~ -3.74; above it = "
        f"no evidence of cointegration -> possible spurious regression)",
    ]
    return "\n".join(lines)


def fair_value_robustness(df: pd.DataFrame) -> str:
    """Does the 'cheap/rich' call survive other reasonable choices?"""
    y = df["DGS10"].to_numpy()
    t = len(df) - 1

    def fit_last(xcols, W, end_offset=0):
        X = np.column_stack([np.ones(len(df))] + [df[c].to_numpy() for c in xcols])
        sl = slice(t - W + 1 - end_offset, t + 1 - end_offset)
        b, f = ols(y[sl], X[sl])
        f = np.asarray(f)
        r = (y[sl] - f) * 100
        res = (y[t] - X[t] @ b) * 100
        r2 = 1 - np.sum((y[sl] - f) ** 2) / np.sum((y[sl] - y[sl].mean()) ** 2)
        return res, res / r.std(ddof=1), r2

    lines = ["  Window sensitivity, DGS10 ~ DFF + T10YIE (today's residual):"]
    for W in (252, 504, 756, 1260):
        res, z, r2 = fit_last(["DFF", "T10YIE"], W)
        lines.append(f"    {W:5d}d: residual {res:+6.1f} bp, z {z:+.2f}, window R^2 {r2:.2f}")
    res, _, _ = fit_last(["DFF", "T10YIE"], FV_WINDOW, end_offset=1)
    lines.append(f"  Out-of-sample (fit ends yesterday, {FV_WINDOW}d): residual {res:+.1f} bp")
    res, z, r2 = fit_last(["DGS2", "T10YIE"], FV_WINDOW)
    lines.append(f"  Alternative DGS10 ~ DGS2 + T10YIE ({FV_WINDOW}d): residual {res:+.1f} bp, "
                 f"z {z:+.2f}, R^2 {r2:.2f}")
    lines.append(f"  2y minus fed funds today: {(df['DGS2'].iloc[-1] - df['DFF'].iloc[-1]) * 100:+.0f} bp")
    return "\n".join(lines)


# ============================================================================
# CHARTS
# ============================================================================
def shade(ax, recessions, inversions):
    for i, (a, b) in enumerate(recessions):
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color="0.80", lw=0,
                   label="NBER recession" if i == 0 else None)
    for i, (a, b) in enumerate(inversions):
        ax.axvspan(a, b, color="#d62728", alpha=0.15, lw=0,
                   label="2s10s inverted" if i == 0 else None)


def chart_spread(df, inversions, path):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    shade(ax1, RECESSIONS, inversions)
    ax1.plot(df.index, df["s2s10s_bp"], color="#1f4e79", lw=1)
    ax1.axhline(0, color="black", lw=0.8)
    ax1.set_ylabel("2s10s (bp)")
    ax1.set_title("U.S. 2s10s Treasury curve (10y minus 2y yield)")
    ax1.legend(loc="upper left", frameon=False)
    last = df.iloc[-1]
    ax1.annotate(f"{last['s2s10s_bp']:.0f} bp", (df.index[-1], last["s2s10s_bp"]),
                 xytext=(5, 0), textcoords="offset points", fontsize=9)

    ax2.plot(df.index, df["s2s10s_z"], color="#1f4e79", lw=1)
    for lvl in (-2, 2):
        ax2.axhline(lvl, color="0.5", ls="--", lw=0.8)
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_ylabel(f"z-score ({Z_WINDOW}d)")
    ax2.set_title(f"Rolling z-score (latest: {last['s2s10s_z']:+.2f})", fontsize=10)
    fig.text(0.01, 0.005, "Source: FRED (DGS2, DGS10); NBER recession dates.", fontsize=8, color="0.4")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def chart_fair_value(df, path):
    d = df.dropna(subset=["fv_10y"])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(d.index, d["DGS10"], color="#1f4e79", lw=1, label="10y actual")
    ax1.plot(d.index, d["fv_10y"], color="#ff7f0e", lw=1, label="10y fair value (rolling OLS)")
    ax1.set_ylabel("Yield (%)")
    ax1.set_title(f"10y Treasury: actual vs fair value  (DGS10 ~ DFF + T10YIE, {FV_WINDOW}d rolling)")
    ax1.legend(loc="upper left", frameon=False)

    ax2.bar(d.index, d["resid_bp"], width=1.0,
            color=np.where(d["resid_bp"] > 0, "#d62728", "#2ca02c"))
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_ylabel("Residual (bp)")
    last = d.iloc[-1]
    ax2.set_title(f"Residual = actual - fair value  (+ = cheap, - = rich).  "
                  f"Latest: {last['resid_bp']:+.0f} bp, z = {last['resid_z']:+.2f}", fontsize=10)
    fig.text(0.01, 0.005, "Source: FRED (DGS10, DFF, T10YIE).", fontsize=8, color="0.4")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ============================================================================
# MAIN
# ============================================================================
def main():
    CHART_DIR.mkdir(exist_ok=True)
    print("Step 1: loading data")
    df, info = build_panel()
    df = add_spread(df)
    df = rolling_fair_value(df)
    inv = inversion_periods(df["s2s10s_bp"])

    chart_spread(df, inv, CHART_DIR / "2s10s_zscore.png")
    chart_fair_value(df, CHART_DIR / "10y_fair_value.png")
    df.to_csv("panel_clean.csv")

    last = df.iloc[-1]
    wd = df.index[-1].date()
    rich_cheap = "cheap" if last["resid_bp"] > 0 else "rich"
    report = f"""
==================== RESULTS (data through {wd}) ====================
STEP 1  DATA
  Range: {info['start']} to {info['end']}  |  {info['n_obs']} trading days  |  {info['years']:.1f} years
  Weekend/holiday rows dropped: {info['calendar_days_dropped']}
  Blank DFF/T10YIE values on trading days (forward-filled, max {MAX_FILL}d): {info['values_forward_filled']}
  Rows still incomplete and dropped: {info['rows_dropped_after_fill']}

STEP 2  2s10s
  Latest 2s10s: {last['s2s10s_bp']:.1f} bp   (10y {last['DGS10']:.2f}%, 2y {last['DGS2']:.2f}%)
  Sample min / max: {df['s2s10s_bp'].min():.0f} bp ({df['s2s10s_bp'].idxmin().date()}) / {df['s2s10s_bp'].max():.0f} bp ({df['s2s10s_bp'].idxmax().date()})
  Inversion episodes (>=5 trading days): {[(a.date().isoformat(), b.date().isoformat()) for a, b in inv]}

STEP 3  2s10s z-score ({Z_WINDOW}-day window)
  Trailing mean: {df['s2s10s_bp'].iloc[-Z_WINDOW:].mean():.1f} bp,  std: {df['s2s10s_bp'].iloc[-Z_WINDOW:].std():.1f} bp
  Latest z-score: {last['s2s10s_z']:+.2f}
  Change in 2s10s over last 20 / 60 trading days: {df['s2s10s_bp'].iloc[-1] - df['s2s10s_bp'].iloc[-21]:+.1f} / {df['s2s10s_bp'].iloc[-1] - df['s2s10s_bp'].iloc[-61]:+.1f} bp
{zscore_robustness(df)}

STEP 4  10y fair value ({FV_WINDOW}-day rolling OLS: DGS10 = a + b*DFF + c*T10YIE)
  Latest coefs: a={last['a_const']:.2f}, b(DFF)={last['b_dff']:.2f}, c(T10YIE)={last['c_t10yie']:.2f}
  Inputs today: DFF {last['DFF']:.2f}%, T10YIE {last['T10YIE']:.2f}%
  Actual 10y {last['DGS10']:.2f}%  vs  fair value {last['fv_10y']:.2f}%
  Residual: {last['resid_bp']:+.1f} bp  ->  10y is {rich_cheap}   |  residual z-score: {last['resid_z']:+.2f}
  Residual 20 trading days ago: {df['resid_bp'].iloc[-21]:+.1f} bp
  R^2 of today's {FV_WINDOW}d window: {last['r2']:.2f}
{fair_value_robustness(df)}

  Full-sample diagnostics (for the 'weaknesses' discussion, not the signal):
{full_sample_diagnostics(df)}

RESUME LINES
  - {info['years']:.0f} years of daily data ({info['start']} to {info['end']}, {info['n_obs']:,} trading days)
  - The 10-year is {rich_cheap} by {abs(last['resid_bp']):.0f} bp vs. fair value (z = {last['resid_z']:+.1f})
  - 2s10s at {last['s2s10s_bp']:.0f} bp, z-score {last['s2s10s_z']:+.1f} vs. its 2-year history
====================================================================="""
    print(report)
    Path("results.txt").write_text(report)


if __name__ == "__main__":
    main()

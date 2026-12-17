"""Task 3: compare nonseasonal ARIMA with weekly SARIMAX on log1p(order intake).

SARIMAX uses weekly AR/MA dynamics and five calendar indicators generated
from dates alone. Validation selects the weekly structure. No test score
is read by order selection or tuning.
"""
from __future__ import annotations

import json
import os
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.stats.stattools import jarque_bera
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX, SARIMAXResultsWrapper
from statsmodels.tsa.stattools import adfuller, kpss

# =============================================================================
# 0. CONFIG and constants
# =============================================================================


def _default_n_jobs() -> int:
    """Number of worker processes: all cores but one, capped at 12 (memory)."""
    return int(max(1, min(12, (os.cpu_count() or 2) - 1)))


@dataclass(frozen=True)
class Task3Config:
    """All tunable constants of Task 3 in one place.

    The test period runs to the last day of the data (2018-08-28); that day is
    flagged as possibly incomplete (``partial_day``) and the keep / drop
    choice is checked in a sensitivity analysis.
    """

    data_start: str = "2016-07-01"
    seasonal_period: int = 7
    # Two-layer temporal split ------------------------------------------------
    valid_train_end: str = "2017-02-28"   # orders fixed on data up to here
    valid_start: str = "2017-03-01"
    valid_end: str = "2017-08-31"
    test_train_end: str = "2017-08-31"    # orders re-fixed on data up to here
    test_start: str = "2017-09-01"        # test_end = last day of the data
    horizon: int = 7                      # forecast 1..7 days ahead
    origin_step: int = 7                  # a new origin every 7 days
    # Order-selection grid ----------------------------------------------------
    p_max: int = 4
    q_max: int = 4
    # Limit short-run orders in the seasonal grid on the small initial sample.
    sarimax_max: int = 2
    weekly_grid: tuple[tuple[int, int], ...] = ((1, 0), (0, 1), (1, 1))
    interval_levels: tuple = (0.95,)
    unit_root_alpha: float = 0.05
    fit_maxiter: int = 200
    n_jobs: int = field(default_factory=_default_n_jobs)
    # Output ------------------------------------------------------------------
    output_dir: str = "Task3_TimeSeries_output"
    figure_dpi: int = 160


CONFIG = Task3Config()

#: Project holiday calendar. Dates are assumed available at forecast time.
#: Only these dates (plus the rule-based White Friday) are admissible calendar regressors.
HOLIDAYS: dict[str, list[tuple[str, str]]] = {
    "eid_holiday": [
        ("2016-07-05", "2016-07-08"),  # Eid ul-Fitr 2016
        ("2016-09-12", "2016-09-14"),  # Eid ul-Adha 2016
        ("2017-06-26", "2017-06-28"),  # Eid ul-Fitr 2017
        ("2017-09-01", "2017-09-04"),  # Eid ul-Adha 2017
        ("2018-06-15", "2018-06-18"),  # Eid ul-Fitr 2018
        ("2018-08-21", "2018-08-23"),  # Eid ul-Adha 2018
    ],
    # Ashura 2018 (2018-09-20/21) lies after the end of the data.
    "ashura": [("2016-10-11", "2016-10-12"), ("2017-09-30", "2017-10-01")],
    "national_day": [
        ("2016-08-14", "2016-08-14"),  # Independence Day
        ("2017-03-23", "2017-03-23"),  # Pakistan Day
        ("2017-08-14", "2017-08-14"),  # Independence Day
        ("2018-03-23", "2018-03-23"),  # Pakistan Day
        ("2018-08-14", "2018-08-14"),  # Independence Day
    ],
}

#: White Friday (Pakistan's Black Friday) window relative to the Friday itself.
WF_WINDOW_BEFORE = 7
WF_WINDOW_AFTER = 2

CALENDAR_COLUMNS = ["eid_holiday", "ashura", "national_day", "wf_window", "wf_day"]
MODEL_COLORS = {"ARIMA": "#0072B2", "SARIMAX": "#D55E00", "Actual": "#20252C"}
#: Event shading colours, chosen so that no shaded event band can be confused
#: with a model's (blue / orange) prediction-interval band.
EVENT_COLORS: dict[str, str] = {
    "eid_holiday": "#009E73",
    "ashura": "#999999",
    "national_day": "#CC79A7",
    "wf_window": "#7570B3",
    "wf_day": "#7570B3",
}


def output_paths(root: Path | str | None = None, cfg: Task3Config = CONFIG) -> dict[str, Path]:
    """Create (if needed) and return the output directory and its figures folder."""
    base = Path(root or Path.cwd()) / cfg.output_dir
    figs = base / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    return {"out": base, "fig": figs}


# =============================================================================
# 1. Data loading and order-level aggregation
# =============================================================================

ITEM_COLUMNS = ["increment_id", "status", "created_at", "grand_total"]


def locate_cleaned_data(start: Path | str | None = None) -> Path:
    """Find ``cleaned_data.csv`` (preferred) or ``cleaned_data.zip``.

    The file is produced by ``01_General_Preprocessing.ipynb``.  The search
    looks in ``start`` (default: current directory), its two parents, and then
    recursively below ``start``.
    """
    start = Path(start or Path.cwd()).resolve()
    for base in [start, *list(start.parents)[:2]]:
        for name in ("cleaned_data.csv", "cleaned_data.zip"):
            if (base / name).exists():
                return base / name
    for name in ("cleaned_data.csv", "cleaned_data.zip"):
        hits = sorted(start.rglob(name))
        if hits:
            return hits[0]
    raise FileNotFoundError(
        "cleaned_data.csv / cleaned_data.zip not found. Run 01_General_Preprocessing.ipynb "
        f"or place the file next to the notebooks (searched from {start})."
    )


def load_item_records(path: Path | str) -> pd.DataFrame:
    """Read the item-level columns needed for Task 3 (zip or csv)."""
    items = pd.read_csv(
        path,
        usecols=ITEM_COLUMNS,
        dtype={"increment_id": str, "status": str},
        low_memory=False,
    )
    items["created_at"] = pd.to_datetime(items["created_at"])
    return items


def aggregate_orders(items: pd.DataFrame) -> pd.DataFrame:
    """Aggregate item records to one row per ``increment_id``.

    ``created_at``, ``grand_total`` and ``status`` must be constant within an
    order and are taken once (``grand_total`` is never summed over items).
    ``in_intake`` marks the orders counted in the target (``grand_total > 0``,
    any status).  ``is_complete`` reproduces the regression task's "valid
    order" (status complete and ``grand_total > 0``) for comparison only.

    Raises
    ------
    ValueError
        If an order has more than one creation date, grand total or status.
    """
    if items[["increment_id", "created_at", "grand_total"]].isna().any().any():
        raise ValueError("Missing order identifier, date or total")
    grouped = items.groupby("increment_id", sort=False)
    n_dates = grouped["created_at"].nunique()
    n_totals = grouped["grand_total"].nunique()
    n_status = grouped["status"].nunique(dropna=False)
    if (n_dates > 1).any() or (n_totals > 1).any() or (n_status > 1).any():
        raise ValueError(
            f"Inconsistent orders: {(n_dates > 1).sum()} with several dates, "
            f"{(n_totals > 1).sum()} with several grand totals, {(n_status > 1).sum()} with several statuses."
        )
    orders = grouped.agg(
        created_at=("created_at", "first"),
        grand_total=("grand_total", "first"),
        status=("status", "first"),
        n_item_records=("created_at", "size"),
    ).reset_index()
    orders["status"] = orders["status"].fillna("(missing)")
    orders["in_intake"] = orders["grand_total"].gt(0)
    orders["is_complete"] = orders["in_intake"] & orders["status"].eq("complete")
    return orders


def order_funnel(items: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    """Record counts at every aggregation / filtering stage (preprocessing audit)."""
    intake = orders[orders["in_intake"]]
    rows = [
        ("Item-level records", len(items)),
        ("Orders (unique increment_id)", len(orders)),
        ("  excluded: grand_total = 0", int(orders["grand_total"].eq(0).sum())),
        ("  excluded: grand_total < 0", int(orders["grand_total"].lt(0).sum())),
        ("Order intake (grand_total > 0, any status) = target", len(intake)),
        ("  ... of which status complete (= regression 'valid orders')", int(intake["status"].eq("complete").sum())),
        ("  ... of which status canceled", int(intake["status"].eq("canceled").sum())),
        ("  ... of which status received", int(intake["status"].eq("received").sum())),
    ]
    return pd.DataFrame(rows, columns=["stage", "count"])


# =============================================================================
# 2. Daily series, month x status evidence, completeness checks
# =============================================================================


def build_daily_counts(orders: pd.DataFrame) -> pd.DataFrame:
    """Daily order intake plus comparison series.

    Columns: ``orders`` (target: intake, grand_total > 0, any status),
    ``complete_orders`` (regression definition), ``canceled_orders`` and
    ``all_orders`` (also grand_total <= 0).  The full calendar range between
    the first and last order date is kept, so missing dates show up as 0.
    """
    idx = pd.date_range(orders["created_at"].min(), orders["created_at"].max(), freq="D", name="date")
    intake = orders[orders["in_intake"]]

    def count(sel: pd.DataFrame) -> pd.Series:
        """Count orders with missing dates as zeros."""
        return sel.groupby("created_at").size().reindex(idx, fill_value=0).astype(int)

    daily = pd.DataFrame({
        "orders": count(intake),
        "complete_orders": count(intake[intake["status"].eq("complete")]),
        "canceled_orders": count(intake[intake["status"].eq("canceled")]),
        "all_orders": count(orders),
    }, index=idx)
    daily["canceled_share"] = daily["canceled_orders"] / daily["orders"].replace(0, np.nan)
    return daily


def month_status_table(orders: pd.DataFrame, top: int = 6) -> pd.DataFrame:
    """Order intake by creation month x status (the evidence for the target choice).

    The ``top`` most frequent statuses get their own column; the rest are
    summed in ``other``.  ``complete_share`` = complete / total.
    """
    intake = orders[orders["in_intake"]].assign(month=lambda o: o["created_at"].dt.to_period("M"))
    tab = intake.pivot_table(index="month", columns="status", values="increment_id", aggfunc="count", fill_value=0)
    keep = intake["status"].value_counts().index[:top].tolist()
    out = tab[keep].copy()
    out["other"] = tab.drop(columns=keep).sum(axis=1)
    out["total"] = tab.sum(axis=1)
    out["complete_share"] = out["complete"] / out["total"]
    out.index = out.index.astype(str)
    return out


def reconcile_months(orders: pd.DataFrame, intake: pd.DataFrame) -> pd.DataFrame:
    """Reconcile unfiltered and positive-total counts by month and status."""
    month = orders["created_at"].dt.strftime("%Y-%m")
    result = intake.copy()
    for label in ("total", "complete", "received", "canceled"):
        subset = orders if label == "total" else orders[orders["status"] == label]
        counts = subset.groupby(month)["grand_total"]
        result[f"all_{label}"] = counts.size().reindex(result.index, fill_value=0)
        result[f"excluded_{label}"] = counts.agg(lambda v: (v <= 0).sum()).reindex(result.index, fill_value=0)
        assert (result[f"all_{label}"] == result[label] + result[f"excluded_{label}"]).all()
    return result


def completeness_check(daily: pd.DataFrame, column: str = "orders") -> dict:
    """Calendar completeness of the daily target: number of days and dates without orders."""
    zero = daily.index[daily[column].eq(0)]
    return {"first_day": daily.index.min(), "last_day": daily.index.max(), "n_days": len(daily),
            "expected_days": (daily.index.max() - daily.index.min()).days + 1,
            "days_without_orders": [d.strftime("%Y-%m-%d") for d in zero]}


def prepare_model_frame(daily: pd.DataFrame) -> pd.DataFrame:
    """Modelling frame: order intake, ``log1p`` target and the partial-day flag.

    The last day of the export (2018-08-28) is flagged ``partial_day``: its
    count may be incomplete.  It is kept by default (it is never part of any
    training sample, only a forecast target) and dropped in a sensitivity check.
    """
    w = daily.copy()
    if (w["orders"] <= 0).any():
        raise ValueError("Days without any order: the target is not defined on every date.")
    w["orders"] = w["orders"].astype(float)
    w["log_orders"] = np.log1p(w["orders"])
    w["partial_day"] = w.index == w.index.max()
    w.index.freq = "D"
    return w


def split_labels(index: pd.DatetimeIndex, end: pd.Timestamp, cfg: Task3Config = CONFIG) -> pd.Series:
    """Label each day as initial-train / validation / test."""
    lab = pd.Series("train (initial)", index=index)
    lab[(index >= cfg.valid_start) & (index <= cfg.valid_end)] = "validation"
    lab[(index >= cfg.test_start) & (index <= end)] = "test"
    return lab


# =============================================================================
# 3. Calendar regressors and event labels
# =============================================================================


def white_friday(year: int) -> pd.Timestamp:
    """White Friday = the day after US Thanksgiving (4th Thursday of November)."""
    nov1 = pd.Timestamp(year=year, month=11, day=1)
    first_thu = nov1 + pd.Timedelta(days=(3 - nov1.dayofweek) % 7)
    return first_thu + pd.Timedelta(days=21 + 1)


def build_calendar(index: pd.DatetimeIndex) -> pd.DataFrame:
    """0/1 calendar features from the project holiday list and the WF rule.

    Columns: ``eid_holiday``, ``ashura``, ``national_day``, ``wf_window``
    (White Friday - 7 .. + 2 days) and ``wf_day`` (the Friday itself, inside the window).  ``any_event``
    is the union. Only the union is restricted to evaluation and plots.
    """
    cal = pd.DataFrame(0, index=index, columns=CALENDAR_COLUMNS, dtype=float)
    for col, ranges in HOLIDAYS.items():
        for a, b in ranges:
            cal.loc[(index >= a) & (index <= b), col] = 1.0
    for year in sorted(set(index.year)):
        bf = white_friday(year)
        win = (index >= bf - pd.Timedelta(days=WF_WINDOW_BEFORE)) & (index <= bf + pd.Timedelta(days=WF_WINDOW_AFTER))
        cal.loc[win, "wf_window"] = 1.0
        cal.loc[index == bf, "wf_day"] = 1.0
    cal["any_event"] = (cal[CALENDAR_COLUMNS].sum(axis=1) > 0).astype(float)
    return cal


def event_table(calendar: pd.DataFrame) -> pd.DataFrame:
    """One row per contiguous event block (for documentation)."""
    rows = []
    for col in CALENDAR_COLUMNS:
        s = calendar[col]
        on = s[s > 0]
        if on.empty:
            continue
        block = (on.index.to_series().diff().dt.days != 1).cumsum()
        for _, dates in on.groupby(block.values):
            rows.append({"event": col, "start": dates.index.min().date(), "end": dates.index.max().date(),
                         "days": len(dates)})
    return pd.DataFrame(rows)


def stl_strength(y: pd.Series, period: int = CONFIG.seasonal_period, robust: bool = True) -> dict:
    """Seasonal and trend strength (Wang, Smith & Hyndman, 2006) from an STL fit.

    ``F_s = max(0, 1 - Var(R) / Var(S + R))``, ``F_t = max(0, 1 - Var(R) / Var(T + R))``.
    """
    res = STL(y, period=period, robust=robust).fit()
    r, s, t = res.resid, res.seasonal, res.trend
    return {
        "robust": robust,
        "seasonal_strength": max(0.0, 1 - np.var(r) / np.var(s + r)),
        "trend_strength": max(0.0, 1 - np.var(r) / np.var(t + r)),
        "stl": res,
    }


def unit_root_table(y: pd.Series, max_d: int = 2, alpha: float = CONFIG.unit_root_alpha) -> pd.DataFrame:
    """ADF (H0: unit root) and KPSS (H0: level stationary) for d = 0..max_d.

    KPSS p-values are truncated to [0.01, 0.10] by the statsmodels look-up
    table; the column ``kpss_p_note`` records the truncation.
    """
    rows = []
    z = y.dropna()
    for d in range(max_d + 1):
        adf_stat, adf_p, adf_lag, *_ = adfuller(z, autolag="AIC")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            kpss_stat, kpss_p, kpss_lag, _ = kpss(z, regression="c", nlags="auto")
        note = ""
        if any("greater than the p-value returned" in str(x.message) for x in w):
            note = "p >= 0.10 (table limit)"
        elif any("smaller than the p-value returned" in str(x.message) for x in w):
            note = "p <= 0.01 (table limit)"
        rows.append({"d": d, "n": len(z), "adf_stat": adf_stat, "adf_p": adf_p, "adf_lags": adf_lag,
                     "kpss_stat": kpss_stat, "kpss_p": kpss_p, "kpss_p_note": note, "kpss_lags": kpss_lag,
                     "stationary_by_both": (adf_p < alpha) and (kpss_p > alpha)})
        z = z.diff().dropna()
    return pd.DataFrame(rows)


def choose_d(table: pd.DataFrame) -> int:
    """Smallest d with ADF p < alpha and KPSS p > alpha."""
    ok = table.loc[table["stationary_by_both"], "d"]
    if ok.empty:
        raise ValueError("No differencing order passed both tests")
    return int(ok.min())


# 4. Model specification, order search and expanding windows

@dataclass(frozen=True)
class ModelSpec:
    """ARIMA when both weekly orders are zero, otherwise weekly SARIMAX."""

    p: int
    d: int
    q: int
    P: int = 0
    Q: int = 0

    @property
    def code(self) -> str:
        """Label used in tables and plots."""
        return "SARIMAX" if self.P or self.Q else "ARIMA"

    @property
    def order(self) -> tuple[int, int, int]:
        """Nonseasonal orders."""
        return self.p, self.d, self.q

    @property
    def seasonal_order(self) -> tuple[int, int, int, int]:
        """Weekly dynamics without seasonal differencing."""
        return (self.P, 0, self.Q, CONFIG.seasonal_period) if self.P or self.Q else (0, 0, 0, 0)

    @property
    def trend(self) -> str:
        """The SARIMAX level is fitted in the regression, avoiding a second intercept."""
        return "c" if self.code == "ARIMA" and self.d == 0 else "n"

    def describe(self) -> str:
        """Readable specification including the seasonal period and calendar."""
        label = f"{self.code}({self.p},{self.d},{self.q})"
        if self.code == "SARIMAX":
            label += f"({self.P},0,{self.Q})[{CONFIG.seasonal_period}] + calendar"
        return label + (" + constant" if self.d == 0 else "")

    def regressors(self, dates: pd.DatetimeIndex, columns: Sequence[str] | None = None) -> pd.DataFrame | None:
        """Select varying indicators on training dates, then reuse that exact column set."""
        if self.code == "ARIMA":
            return None
        x = build_calendar(dates)[CALENDAR_COLUMNS].copy()
        if self.d == 0:
            x.insert(0, "level", 1.0)
        if columns is None:
            columns = [c for c in x if c == "level" or x[c].nunique() > 1]
        assert set(columns) <= set(CALENDAR_COLUMNS) | {"level"}
        return x.loc[:, list(columns)] if len(columns) else None


def _converged(res: SARIMAXResultsWrapper) -> bool:
    """Optimizer convergence flag of a statsmodels results object."""
    return bool(res.mle_retvals.get("converged", True)) if res.mle_retvals else True


def _fit_sarimax(spec: ModelSpec, y: pd.Series, maxiter: int, start_params: np.ndarray | pd.Series | None = None) -> SARIMAXResultsWrapper:
    """One maximum-likelihood fit (L-BFGS, Powell fallback, restart if not converged)."""
    model = SARIMAX(y, exog=spec.regressors(y.index), order=spec.order,
                    seasonal_order=spec.seasonal_order, trend=spec.trend, enforce_stationarity=True, enforce_invertibility=True)
    res = None
    # L-BFGS first; derivative-free Powell if the Kalman initialisation fails numerically.
    for method in ("lbfgs", "powell"):
        try:
            res = model.fit(start_params=start_params, disp=False,
                            maxiter=maxiter if method == "lbfgs" else 5 * maxiter, method=method)
            break
        except (np.linalg.LinAlgError, ValueError) as exc:  # pragma: no cover - rare
            warnings.warn(f"{method} failed for {spec.describe()}: {exc}")
            start_params = None
    if res is None:
        raise RuntimeError(f"Could not fit {spec.describe()}")
    if not _converged(res):
        # Flat likelihood: restart L-BFGS from the last iterate with more iterations.
        try:
            res2 = model.fit(start_params=res.params, disp=False, maxiter=5 * maxiter)
            if res2.llf >= res.llf - 1e-8:
                res = res2
        except (np.linalg.LinAlgError, ValueError):  # pragma: no cover - keep first fit
            pass
    if not _converged(res):
        # Retry a flat likelihood without gradients. The selection never uses test errors.
        try:
            alt = model.fit(start_params=res.params, method="powell", maxiter=maxiter, disp=False)
            if _converged(alt) and np.isfinite(alt.llf) and alt.llf >= res.llf - 1e-6:
                res = alt
        except (ValueError, np.linalg.LinAlgError):
            pass
    return res


def fit_spec(spec: ModelSpec, y: pd.Series) -> SARIMAXResultsWrapper:
    """Estimate one fully specified model on a contiguous daily training sample."""
    assert y.index.equals(pd.date_range(y.index[0], y.index[-1])) and y.notna().all()
    y = y.copy()
    y.index.freq = "D"
    with warnings.catch_warnings(record=True):
        # Keep the convergence status of the final iterate in every output table.
        warnings.simplefilter("always")
        return _fit_sarimax(spec, y, CONFIG.fit_maxiter)


def _aic_worker(spec: ModelSpec, train: pd.Series) -> dict:
    """Evaluate one combination of short-run and weekly orders."""
    start = time.perf_counter()
    try:
        result = fit_spec(spec, train)
        aic, conv = result.aic, _converged(result)
    except RuntimeError:
        aic, conv = np.inf, False
    return dict(model=spec.code, **asdict(spec), aic=aic, converged=conv,
                seconds=time.perf_counter() - start)


def select_orders(train: pd.Series, family: str, d: int, cutoff: str,
                  weekly: tuple[int, int] = (0, 0)) -> tuple[ModelSpec, pd.DataFrame]:
    """Minimize training AIC within one model family and weekly configuration."""
    assert train.index.max() == pd.Timestamp(cutoff)
    if family == "ARIMA" and weekly == (0, 0):
        p_max, q_max = CONFIG.p_max, CONFIG.q_max
    elif family == "SARIMAX" and weekly in CONFIG.weekly_grid:
        p_max = q_max = CONFIG.sarimax_max
    else:
        raise ValueError(f"Inconsistent family and seasonal orders: {family}, {weekly}")
    grid = [ModelSpec(p, d, q, *weekly) for p in range(p_max + 1) for q in range(q_max + 1)]
    table = pd.DataFrame(Parallel(n_jobs=CONFIG.n_jobs)(
        delayed(_aic_worker)(spec, train) for spec in grid))
    eligible = table.loc[table.converged & np.isfinite(table.aic)]
    if eligible.empty:
        raise RuntimeError(f"No converged fit for {family}")
    best = eligible.aic.idxmin()
    table["selected"] = table.index == best
    table["train_end"] = cutoff
    return grid[best], table.sort_values("aic").reset_index(drop=True)


def make_origins(eval_start: str | pd.Timestamp, eval_end: str | pd.Timestamp,
                 step: int = CONFIG.origin_step) -> list[pd.Timestamp]:
    """Forecast origins (last training day): eval_start - 1, then every ``step`` days."""
    origin = pd.Timestamp(eval_start) - pd.Timedelta(days=1)
    end = pd.Timestamp(eval_end)
    out = []
    while origin < end:
        out.append(origin)
        origin += pd.Timedelta(days=step)
    return out


def forecast_origin(spec: ModelSpec, train: pd.Series, target: pd.DatetimeIndex) -> pd.DataFrame:
    """Fit through the origin, then form median forecasts and central log-normal intervals."""
    origin = train.index[-1]
    assert train.index.max() < target.min()
    assert target.equals(pd.date_range(origin + pd.Timedelta(days=1), periods=len(target)))
    start = time.perf_counter()
    fit = fit_spec(spec, train)
    elapsed = time.perf_counter() - start
    columns = list(fit.model.exog_names or [])
    future = spec.regressors(target, columns)
    if future is not None:
        assert list(future.columns) == columns and future.index.equals(target)
    fc = fit.get_forecast(steps=len(target), exog=future)
    assert fc.predicted_mean.index.equals(target)
    mu = np.asarray(fc.predicted_mean)
    se = np.sqrt(np.asarray(fc.var_pred_mean))
    if not np.isfinite(mu).all() or not np.isfinite(se).all():
        raise RuntimeError(f"Non-finite forecast at {origin}")
    out = pd.DataFrame(dict(model=spec.code, origin=origin, date=target, h=np.arange(1, len(target)+1),
                            regressors="|".join(columns),
                            pred_log=mu, se_log=se, fit_seconds=elapsed, converged=_converged(fit)))
    for level in CONFIG.interval_levels:
        z = stats.norm.ppf(0.5 + level / 2)
        tag = int(round(level * 100))
        out[f"lo{tag}_log"] = mu - z * se
        out[f"hi{tag}_log"] = mu + z * se
    return out


def rolling_forecast(spec: ModelSpec, frame: pd.DataFrame, start: str, end: str | pd.Timestamp) -> pd.DataFrame:
    """Tile the block without overlap. Workers receive training targets and future dates only."""
    end = pd.Timestamp(end)
    jobs = []
    for origin in make_origins(start, end):
        target = pd.date_range(origin + pd.Timedelta(days=1), min(end, origin + pd.Timedelta(days=CONFIG.horizon)))
        jobs.append(delayed(forecast_origin)(spec, frame.loc[:origin, "log_orders"].copy(), target))
    fc = pd.concat(Parallel(n_jobs=CONFIG.n_jobs)(jobs), ignore_index=True)
    assert pd.DatetimeIndex(fc.date).equals(pd.date_range(start, end))
    assert (fc.date - fc.origin).dt.days.eq(fc.h).all()
    return attach_actuals(fc, frame, build_calendar(frame.index))


def attach_actuals(fc: pd.DataFrame, frame: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    """Add actual values, back-transformed forecasts/intervals and day-type labels."""
    fc = fc.copy()
    fc["actual_log"] = frame.loc[fc["date"], "log_orders"].to_numpy()
    fc["actual"] = frame.loc[fc["date"], "orders"].to_numpy()
    fc["partial_day"] = frame.loc[fc["date"], "partial_day"].to_numpy().astype(bool)
    fc["pred"] = np.expm1(fc["pred_log"])
    for col in [c for c in fc.columns if (c.startswith("lo") or c.startswith("hi")) and "_log" in c]:
        fc[col.replace("_log", "")] = np.expm1(fc[col])
    ev = calendar.loc[fc["date"]]
    fc["day_type"] = np.where(ev["any_event"].to_numpy() > 0, "calendar event", "ordinary")
    fc["event_name"] = [
        "|".join(c for c in CALENDAR_COLUMNS if row[c] > 0) for _, row in ev.iterrows()
    ]
    return fc


# =============================================================================
# 5. Metrics and the Diebold-Mariano test
# =============================================================================


def mase_scale(orders_train: pd.Series, m: int = CONFIG.seasonal_period) -> float:
    """In-sample MAE of the seasonal naive method on a training segment (original units)."""
    return float(np.nanmean(np.abs(orders_train - orders_train.shift(m))))


def point_metrics(actual: np.ndarray, pred: np.ndarray, actual_log: np.ndarray,
                  pred_log: np.ndarray, scale: float) -> dict:
    """MAE, RMSE, sMAPE (%), MAPE (%), MASE and RMSLE for one set of forecasts."""
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    err = a - p
    mae = float(np.mean(np.abs(err)))
    return {
        "n": int(len(a)),
        "MAE": mae,
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "sMAPE": float(np.mean(2 * np.abs(err) / (np.abs(a) + np.abs(p))) * 100),
        "MAPE": float(np.mean(np.abs(err) / np.abs(a)) * 100),
        "MASE": mae / scale,
        "RMSLE": float(np.sqrt(np.mean((np.asarray(actual_log) - np.asarray(pred_log)) ** 2))),
        "bias": float(np.mean(p - a)),
    }


def interval_metrics(actual: np.ndarray, lo: np.ndarray, hi: np.ndarray, level: float) -> dict:
    """Empirical coverage, mean width and mean interval (Winkler) score.

    IS = (hi - lo) + (2/alpha)(lo - y)1{y < lo} + (2/alpha)(y - hi)1{y > hi},
    alpha = 1 - level (Gneiting & Raftery, 2007).  Lower is better.
    """
    a, lo, hi = (np.asarray(x, float) for x in (actual, lo, hi))
    alpha = 1 - level
    score = (hi - lo) + (2 / alpha) * (lo - a) * (a < lo) + (2 / alpha) * (a - hi) * (a > hi)
    return {"coverage": float(np.mean((a >= lo) & (a <= hi))), "width": float(np.mean(hi - lo)),
            "interval_score": float(np.mean(score))}


def evaluate(fc: pd.DataFrame, scale: float, by: str | list[str] | None = None,
             exclude_partial: bool = False) -> pd.DataFrame:
    """Point and interval metrics, optionally grouped (e.g. by ``h`` or ``day_type``).

    ``exclude_partial=True`` drops the possibly incomplete last day of the
    export (sensitivity analysis); by default every day is scored.
    """
    data = fc[~fc["partial_day"]] if exclude_partial else fc
    groups = [((), data)] if by is None else data.groupby(by)
    rows = []
    for key, g in groups:
        row = {}
        if by is not None:
            keys = key if isinstance(key, tuple) else (key,)
            for name, val in zip([by] if isinstance(by, str) else by, keys):
                row[name] = val
        row.update(point_metrics(g["actual"], g["pred"], g["actual_log"], g["pred_log"], scale))
        for level in CONFIG.interval_levels:
            tag = int(round(level * 100))
            im = interval_metrics(g["actual"], g[f"lo{tag}"], g[f"hi{tag}"], level)
            row.update({f"cov{tag}": im["coverage"], f"width{tag}": im["width"], f"IS{tag}": im["interval_score"]})
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_models(fcs: dict[str, pd.DataFrame], scale: float, by: str | list[str] | None = None,
                    exclude_partial: bool = False) -> pd.DataFrame:
    """:func:`evaluate` for several models; adds a leading ``model`` column."""
    parts = []
    for code, fc in fcs.items():
        t = evaluate(fc, scale, by=by, exclude_partial=exclude_partial)
        t.insert(0, "model", code)
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


def save_forecasts(fc: pd.DataFrame, path: Path) -> None:
    """Write rolling forecasts to CSV (dates as ISO strings)."""
    fc.to_csv(path, index=False, date_format="%Y-%m-%d")


def dm_test(loss_a: np.ndarray, loss_b: np.ndarray, h: int = 1, hln: bool = True) -> dict:
    """Diebold-Mariano test of equal predictive accuracy with the HLN correction.

    d_t = loss_a - loss_b (negative mean => model A more accurate).  The
    long-run variance uses autocovariances up to lag h-1 (rectangular kernel;
    falls back to lag 0 if the estimate is not positive).  With ``hln`` the
    statistic is multiplied by sqrt((n + 1 - 2h + h(h-1)/n) / n) and compared
    with Student-t(n-1) (Harvey, Leybourne & Newbold, 1997).  Two-sided p.
    """
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    if not np.isfinite(d).all() or len(d) <= h:
        raise ValueError("DM requires finite paired losses and n > h")
    n = len(d)
    dbar = d.mean()
    dc = d - dbar
    gam = [np.sum(dc[k:] * dc[:n - k]) / n for k in range(h)]
    lrv = gam[0] + 2 * sum(gam[1:])
    fallback = bool(lrv <= 0)
    if fallback:
        lrv = gam[0]
    stat = dbar / np.sqrt(lrv / n) if lrv > 0 else np.nan
    if hln:
        stat *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return {"n": n, "mean_loss_diff": float(dbar), "dm_stat": float(stat), "p_value": float(p),
            "hac_lag": 0 if fallback else h - 1, "variance_fallback": fallback}


def pooled_dm(pair: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Test equal loss on matched test dates. Negative differences favor SARIMAX.

    A six-lag cutoff approximates dependence across the seven mixed horizons.
    Report the primary squared log loss and the absolute loss behind MAE.
    """
    a, b = pair["SARIMAX"], pair["ARIMA"]
    keys = ["date", "origin", "h", "actual", "actual_log"]
    pd.testing.assert_frame_equal(a[keys], b[keys])
    assert a.date.is_unique and a.date.is_monotonic_increasing
    squared = dm_test((a.actual_log - a.pred_log)**2, (b.actual_log - b.pred_log)**2,
                      h=CONFIG.horizon)
    absolute = dm_test((a.actual - a.pred).abs(), (b.actual - b.pred).abs(),
                       h=CONFIG.horizon)
    return pd.DataFrame([dict(loss="sq_log", **squared), dict(loss="abs", **absolute)])


# 6. Residual and parameter diagnostics

def coefficient_table(res: SARIMAXResultsWrapper) -> pd.DataFrame:
    """Coefficients with s.e., p-values, 95% CI and multiplicative effects.

    For regressors on the log1p scale, exp(coef) is the multiplicative effect on
    (orders + 1) -- approximately the effect on orders -- holding the ARMA
    error at its expected value.
    """
    ci = res.conf_int()
    tab = pd.DataFrame({"coef": res.params, "std_err": res.bse, "z": res.tvalues, "p_value": res.pvalues,
                        "ci_low": ci.iloc[:, 0], "ci_high": ci.iloc[:, 1]})
    tab["exp_coef"] = np.exp(tab["coef"])
    tab["exp_ci_low"] = np.exp(tab["ci_low"])
    tab["exp_ci_high"] = np.exp(tab["ci_high"])
    tab["pct_effect"] = (tab["exp_coef"] - 1) * 100
    exog_names = set(res.model.exog_names or []) & set(CALENDAR_COLUMNS)
    tab.loc[~tab.index.isin(exog_names), ["exp_coef", "exp_ci_low", "exp_ci_high", "pct_effect"]] = np.nan
    tab["term_type"] = [
        "regressor" if n in exog_names else
        "intercept" if n in ("intercept", "level") else
        "variance" if n == "sigma2" else "ARMA" for n in tab.index
    ]
    tab.index.name = "term"
    return tab


def root_table(res: SARIMAXResultsWrapper) -> pd.DataFrame:
    """Roots of the (reduced-form) AR and MA polynomials and their moduli.

    Stationarity (AR) / invertibility (MA) require every modulus > 1.  For a
    complex root, ``period_days`` = 2*pi / |arg(root)| is the length of the
    cycle it generates (e.g. 3.5 = the second weekly harmonic).
    """
    rows = []
    for kind, roots in (("AR", res.arroots), ("MA", res.maroots)):
        for r in np.atleast_1d(roots):
            ang = abs(np.angle(r))
            rows.append({"polynomial": kind, "root": complex(r), "modulus": float(np.abs(r)),
                         "period_days": float(2 * np.pi / ang) if abs(complex(r).imag) > 1e-8 else np.nan,
                         "outside_unit_circle": bool(np.abs(r) > 1)})
    return pd.DataFrame(rows, columns=["polynomial", "root", "modulus", "period_days", "outside_unit_circle"])


def model_residuals(res: SARIMAXResultsWrapper) -> pd.Series:
    """One-step-ahead residuals without the diffuse burn-in and missing days."""
    r = pd.Series(np.asarray(res.resid), index=res.model._index)
    burn = int(getattr(res, "loglikelihood_burn", 0) or 0)
    return r.iloc[burn:].dropna()


def n_arma_params(spec: ModelSpec) -> int:
    """Number of ARMA coefficients (degrees of freedom removed in Ljung-Box)."""
    p, _, q = spec.order
    return p + q + spec.P + spec.Q


def residual_tests(res: SARIMAXResultsWrapper, spec: ModelSpec, lags: Sequence[int] = (7, 14, 28), arch_lags: int = 7) -> pd.DataFrame:
    """Ljung-Box (df adjusted for ARMA terms), ARCH-LM and Jarque-Bera tests."""
    r = model_residuals(res)
    rows = []
    lb = acorr_ljungbox(r, lags=list(lags), model_df=n_arma_params(spec))
    for lag in lags:
        df = lag - n_arma_params(spec)
        rows.append({"test": f"Ljung-Box lag {lag}", "statistic": lb.loc[lag, "lb_stat"],
                     "df": df, "p_value": lb.loc[lag, "lb_pvalue"] if df > 0 else np.nan,
                     "H0": "no autocorrelation" if df > 0 else "not testable: df <= 0 (lag <= number of ARMA terms)"})
    lm, lm_p, _, _ = het_arch(r, nlags=arch_lags)
    rows.append({"test": f"ARCH-LM lag {arch_lags}", "statistic": lm, "df": arch_lags, "p_value": lm_p,
                 "H0": "no ARCH effect"})
    jb, jb_p, skew, kurt = jarque_bera(r)
    rows.append({"test": "Jarque-Bera", "statistic": jb, "df": 2, "p_value": jb_p,
                 "H0": f"normal (skew={skew:.2f}, kurtosis={kurt:.2f})"})
    out = pd.DataFrame(rows)
    out["reject_5pct"] = out["p_value"].lt(0.05).astype("boolean").mask(out["p_value"].isna())
    return out

# 7. Plotting and export

def set_plot_style() -> None:
    """Consistent, readable matplotlib defaults for all Task 3 figures."""
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": CONFIG.figure_dpi, "savefig.bbox": "tight",
        "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 12, "axes.labelsize": 10, "legend.fontsize": 9, "font.size": 10,
    })


def save_figure(fig: plt.Figure, name: str, fig_dir: Path) -> Path:
    """Save ``fig`` as PNG (dpi from CONFIG) and return the path."""
    path = Path(fig_dir) / f"{name}.png"
    fig.savefig(path, dpi=CONFIG.figure_dpi, bbox_inches="tight")
    return path


def shade_events(ax: plt.Axes, calendar: pd.DataFrame, start: str | pd.Timestamp | None = None, end: str | pd.Timestamp | None = None, legend: bool = True,
                 columns: Sequence[str] = ("eid_holiday", "ashura", "national_day", "wf_window")) -> None:
    """Shade project calendar events on a time axis."""
    cal = calendar.loc[start:end]
    seen = set()
    for col in columns:
        on = cal.index[cal[col] > 0]
        if len(on) == 0:
            continue
        block = (on.to_series().diff().dt.days != 1).cumsum()
        for _, dates in on.to_series().groupby(block.values):
            lab = col if (legend and col not in seen) else None
            ax.axvspan(dates.min() - pd.Timedelta(hours=12), dates.max() + pd.Timedelta(hours=12),
                       color=EVENT_COLORS[col], alpha=0.18, lw=0, label=lab)
            seen.add(col)


def save_json(obj: dict, path: Path) -> None:
    """Write a JSON file with numpy/pandas types converted."""
    def conv(o: Any) -> Any:
        """Convert scalars and dates for JSON."""
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (pd.Timestamp,)):
            return str(o.date())
        if isinstance(o, tuple):
            return list(o)
        raise TypeError(type(o))
    Path(path).write_text(json.dumps(obj, indent=2, default=conv), encoding="utf-8")


def load_json(path: Path) -> dict:
    """Read a JSON file written by :func:`save_json`."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _fmt_date_axis(ax: plt.Axes) -> None:
    """Set concise date ticks."""
    import matplotlib.dates as mdates
    loc = mdates.AutoDateLocator(minticks=4, maxticks=10)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))


def plot_series_overview(daily: pd.DataFrame, calendar: pd.DataFrame) -> plt.Figure:
    """daily order intake vs complete orders (linear and log scale).

    Recorded completions fall to almost zero from mid-2018, while intake
    continues: the reason
    for using intake as the target.  The possibly incomplete last day is marked.
    """
    fig, axes = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True)
    last = daily.index.max()
    for ax, log in zip(axes, (False, True)):
        shade_events(ax, calendar, daily.index.min(), last, legend=not log)
        ax.plot(daily.index, daily["orders"], color=MODEL_COLORS["Actual"], lw=0.9,
                label="Order intake (grand_total > 0, any status) = target")
        ax.plot(daily.index, daily["complete_orders"].clip(lower=0.5 if log else 0), color=MODEL_COLORS["SARIMAX"],
                lw=0.8, alpha=0.9, label="Complete orders (regression-task definition)")
        ax.scatter([last], [daily.loc[last, "orders"]], marker="x", s=60, color=MODEL_COLORS["ARIMA"], zorder=4,
                   label=f"Last day {last.date()} (possibly incomplete)")
        if log:
            ax.set_yscale("log")
            ax.set_ylabel("Orders per day (log scale)")
            ax.text(0.995, 0.03, "days with 0 complete orders are drawn at 0.5", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=8, color=MODEL_COLORS["SARIMAX"])
        else:
            ax.set_ylabel("Orders per day")
        _fmt_date_axis(ax)
    axes[0].set_title("Daily order intake vs complete orders: recent completion shares fall sharply")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8)
    axes[1].set_xlabel("Date")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    return fig


def plot_month_status(table: pd.DataFrame) -> plt.Figure:
    """monthly order intake by status (stacked) and the complete share."""
    status_cols = [c for c in table.columns if c not in ("total", "complete_share")]
    palette = {"complete": "#009E73", "canceled": MODEL_COLORS["SARIMAX"], "received": "#E69F00",
               "order_refunded": "#56B4E9", "refund": MODEL_COLORS["ARIMA"], "cod": "#CC79A7",
               "other": "#999999"}
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    x = np.arange(len(table))
    bottom = np.zeros(len(table))
    for c in status_cols:
        axes[0].bar(x, table[c], bottom=bottom, color=palette.get(c, "#BBBBBB"), edgecolor="white", lw=0.3, label=c)
        bottom += table[c].to_numpy()
    axes[0].set_ylabel("Orders per month")
    axes[0].set_title("Monthly order intake by status: 'complete' collapses from 2018-05 while 'received' accumulates")
    axes[0].legend(ncol=1, fontsize=8, loc="upper left", bbox_to_anchor=(1.005, 1))
    axes[1].plot(x, table["complete_share"] * 100, marker="o", color="#009E73")
    axes[1].set_ylabel("Complete share (%)")
    axes[1].set_ylim(0, 100)
    axes[1].set_xticks(x, table.index, rotation=90, fontsize=8)
    axes[1].set_xlabel("Month of order creation")
    fig.tight_layout()
    return fig


def plot_weekday_profile(frame: pd.DataFrame, end: str) -> plt.Figure:
    """weekday box plots of log1p orders and median weekday profile."""
    seg = frame.loc[:end]
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    groups = [seg.loc[seg.index.dayofweek == i, "log_orders"].to_numpy() for i in range(7)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    axes[0].boxplot(groups, tick_labels=names, showfliers=True, flierprops={"markersize": 3})
    axes[0].set_title(f"log1p(order intake) by weekday ({seg.index.min().date()} to {end})")
    axes[0].set_ylabel("log1p(orders)")
    axes[0].set_xlabel("Weekday")
    med = [np.log1p(np.median(np.expm1(g))) for g in groups]
    rel = np.expm1(np.array(med)) / np.mean(np.expm1(med))
    axes[1].bar(names, rel, color=[MODEL_COLORS["SARIMAX"] if n == "Sun" else MODEL_COLORS["ARIMA"] for n in names])
    axes[1].axhline(1, color="black", lw=0.8)
    axes[1].set_title("Median weekday level relative to the weekday average")
    axes[1].set_ylabel("Relative level")
    axes[1].set_xlabel("Weekday")
    fig.tight_layout()
    return fig


def plot_stl(stl_res: Any, title: str) -> plt.Figure:
    """robust STL decomposition panels."""
    fig, axes = plt.subplots(4, 1, figsize=(13, 8), sharex=True)
    comps = [("Observed log1p(orders)", stl_res.observed), ("Trend", stl_res.trend),
             ("Weekly seasonal", stl_res.seasonal), ("Remainder", stl_res.resid)]
    for ax, (name, s) in zip(axes, comps):
        if name == "Remainder":
            ax.scatter(s.index, s, s=4, color=MODEL_COLORS["ARIMA"])
            ax.axhline(0, color="black", lw=0.6)
        else:
            ax.plot(s.index, s, color=MODEL_COLORS["ARIMA"] if name != "Observed log1p(orders)" else "black", lw=0.9)
        ax.set_ylabel(name, fontsize=8)
        _fmt_date_axis(ax)
    axes[0].set_title(title)
    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    return fig


def plot_acf_pacf(series: dict[str, pd.Series], lags: int = 35) -> plt.Figure:
    """ACF and PACF panels, one row per series (e.g. d = 0 and d = 1)."""
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    fig, axes = plt.subplots(len(series), 2, figsize=(13, 3.2 * len(series)))
    axes = np.atleast_2d(axes)
    for row, (name, s) in zip(axes, series.items()):
        plot_acf(s.dropna(), lags=lags, ax=row[0], zero=False, color=MODEL_COLORS["ARIMA"],
                 vlines_kwargs={"colors": MODEL_COLORS["ARIMA"]})
        plot_pacf(s.dropna(), lags=lags, ax=row[1], zero=False, method="ywm", color=MODEL_COLORS["ARIMA"],
                  vlines_kwargs={"colors": MODEL_COLORS["ARIMA"]})
        row[0].set_title(f"ACF: {name}")
        row[1].set_title(f"PACF: {name}")
        for ax in row:
            for k in range(7, lags + 1, 7):
                ax.axvline(k, color="#E69F00", lw=0.6, alpha=0.6)
            ax.set_xlabel("Lag (days); orange lines = multiples of 7")
    fig.tight_layout()
    return fig


def plot_forecast_overlay(frame: pd.DataFrame, fcs: dict[str, pd.DataFrame], calendar: pd.DataFrame,
                          interval_model: str, start: str | pd.Timestamp | None = None, end: str | pd.Timestamp | None = None, log: bool = False,
                          ax: plt.Axes | None = None, title: str | None = None, level: int = 95,
                          labels: dict[str, str] | None = None, legend: str | None = "upper left") -> plt.Axes:
    """Rolling 1-7-day forecasts of several models over the actual series.

    The ``level``% prediction interval of ``interval_model`` is shaded; dotted
    vertical lines mark forecast origins.  ``labels`` optionally renames
    models in the legend (colours always follow the model code).  ``legend``
    is a matplotlib location, ``"below"`` (outside, under the axes) or None.
    """
    labels = labels or {}
    if ax is None:
        _, ax = plt.subplots(figsize=(13, 4.5))
    any_fc = next(iter(fcs.values()))
    start = pd.Timestamp(start or any_fc["date"].min())
    end = pd.Timestamp(end or any_fc["date"].max())
    act = frame.loc[start:end, "orders"]
    shade_events(ax, calendar, start, end)
    fi = fcs[interval_model]
    fi = fi[(fi["date"] >= start) & (fi["date"] <= end)]
    for _, blk in fi.groupby("origin"):
        ax.fill_between(blk["date"], blk[f"lo{level}"], blk[f"hi{level}"], color=MODEL_COLORS.get(interval_model, "#888"),
                        alpha=0.18, lw=0)
    ax.plot([], [], color=MODEL_COLORS.get(interval_model, "#888"), alpha=0.3, lw=6,
            label=f"{labels.get(interval_model, interval_model)} {level}% interval")
    ax.plot(act.index, act, color=MODEL_COLORS["Actual"], lw=1.1, marker="o", ms=2, label="Actual")
    for code, fc in fcs.items():
        f = fc[(fc["date"] >= start) & (fc["date"] <= end)]
        first = True
        for _, blk in f.groupby("origin"):
            ax.plot(blk["date"], blk["pred"], color=MODEL_COLORS.get(code, "#888"), lw=1.3,
                    ls="--" if code == "ARIMA" else "-", label=labels.get(code, code) if first else None)
            first = False
    for o in sorted(fi["origin"].unique()):
        ax.axvline(pd.Timestamp(o) + pd.Timedelta(hours=12), color="#BBBBBB", lw=0.5, ls=":")
    if log:
        ax.set_yscale("log")
    ax.set_ylabel("Orders per day" + (" (log scale)" if log else ""))
    ax.set_xlabel("Date")
    _fmt_date_axis(ax)
    if title:
        ax.set_title(title)
    if legend == "below":
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, fontsize=8, frameon=False)
    elif legend:
        ax.legend(loc=legend, ncol=4, fontsize=8)
    return ax


def plot_error_by_h(by_h: pd.DataFrame, metrics: Sequence[str] = ("MASE", "RMSLE"), title: str = "") -> plt.Figure:
    """Error metric against forecast horizon h for several models (column ``model``)."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(6.2 * len(metrics), 4))
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, metrics):
        for code, g in by_h.groupby("model", sort=False):
            ax.plot(g["h"], g[m], marker="o", color=MODEL_COLORS.get(code, "#888"), label=code)
        ax.set_xlabel("Forecast horizon h (days ahead)")
        ax.set_ylabel(m)
        ax.set_title(f"{m} by horizon")
        ax.set_xticks(range(1, CONFIG.horizon + 1))
    axes[0].legend()
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_event_vs_ordinary(by_type: pd.DataFrame, metrics: Sequence[str] = ("MAE", "RMSLE", "sMAPE"),
                           title: str = "") -> plt.Figure:
    """Grouped bars: error on calendar-event days vs ordinary days per model."""
    types = list(by_type["day_type"].unique())
    models = list(by_type["model"].unique())
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4.2))
    axes = np.atleast_1d(axes)
    w = 0.8 / len(models)
    for ax, m in zip(axes, metrics):
        for i, code in enumerate(models):
            g = by_type[by_type["model"] == code].set_index("day_type").reindex(types)
            ax.bar(np.arange(len(types)) + (i - (len(models) - 1) / 2) * w, g[m], width=w,
                   color=MODEL_COLORS.get(code, "#888"), edgecolor="black", lw=0.5, label=code)
        ns = by_type.drop_duplicates("day_type").set_index("day_type")["n"].reindex(types)
        ax.set_xticks(range(len(types)), [f"{t}\n(n={int(ns[t])})" for t in types])
        ax.set_title(m)
        ax.set_ylabel(m)
    axes[0].legend()
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_residual_panels(results: dict[str, tuple], lags: int = 35) -> plt.Figure:
    """residual diagnostics (time plot, ACF, histogram, Q-Q) per model.

    ``results`` maps model code -> (statsmodels results, ModelSpec).
    """
    from statsmodels.graphics.tsaplots import plot_acf
    fig, axes = plt.subplots(len(results), 4, figsize=(17, 3.6 * len(results)))
    axes = np.atleast_2d(axes)
    for row, (code, (res, spec)) in zip(axes, results.items()):
        r = model_residuals(res)
        z = (r - r.mean()) / r.std()
        col = MODEL_COLORS.get(code, "#888")
        row[0].plot(r.index, r, color=col, lw=0.7)
        row[0].axhline(0, color="black", lw=0.6)
        row[0].set_title(f"{code}: residuals over time")
        row[0].set_ylabel("log-scale residual")
        _fmt_date_axis(row[0])
        plot_acf(r, lags=lags, ax=row[1], zero=False, color=col, vlines_kwargs={"colors": col})
        row[1].set_title(f"{code}: residual ACF")
        row[1].set_xlabel("Lag (days)")
        row[2].hist(z, bins=40, density=True, color=col, alpha=0.7, edgecolor="white")
        xs = np.linspace(-5, 5, 200)
        row[2].plot(xs, stats.norm.pdf(xs), color="black", lw=1, label="N(0,1)")
        row[2].set_title(f"{code}: standardised residuals")
        row[2].set_xlim(-6, 6)
        row[2].legend(fontsize=8)
        (osm, osr), (slope, inter, _) = stats.probplot(z, dist="norm")
        row[3].scatter(osm, osr, s=6, color=col)
        row[3].plot(osm, slope * osm + inter, color="black", lw=1)
        row[3].set_title(f"{code}: normal Q-Q")
        row[3].set_xlabel("Theoretical quantile")
        row[3].set_ylabel("Sample quantile")
    fig.tight_layout()
    return fig


def plot_timeline(end: pd.Timestamp, cfg: Task3Config = CONFIG) -> plt.Figure:
    """Evaluation design: initial training, validation and test blocks with origins."""
    fig, ax = plt.subplots(figsize=(13, 2.6))
    blocks = [
        ("Validation block: fit window (expanding)", cfg.data_start, cfg.valid_train_end, 1, MODEL_COLORS["ARIMA"]),
        ("Validation (select)", cfg.valid_start, cfg.valid_end, 1, "#E69F00"),
        ("Test block: fit window (expanding)", cfg.data_start, cfg.test_train_end, 0, MODEL_COLORS["ARIMA"]),
        ("Test (report only)", cfg.test_start, str(end.date()), 0, MODEL_COLORS["SARIMAX"]),
    ]
    for label, a, b, yv, col in blocks:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        ax.barh(yv, (b - a).days + 1, left=a, height=0.5, color=col, alpha=0.75, edgecolor="black")
        ax.text(a + (b - a) / 2, yv, label, ha="center", va="center", fontsize=8, color="white", fontweight="bold")
    for o in make_origins(cfg.valid_start, cfg.valid_end):
        ax.plot([o, o], [0.72, 0.8], color="black", lw=0.6)
    for o in make_origins(cfg.test_start, end):
        ax.plot([o, o], [-0.28, -0.2], color="black", lw=0.6)
    ax.set_yticks([1, 0], ["Validation\nexperiment", "Test\nexperiment"])
    ax.set_title("Two-layer rolling-origin design (ticks = forecast origins every 7 days, horizon 1-7 days)")
    _fmt_date_axis(ax)
    ax.grid(False)
    fig.tight_layout()
    return fig


# 8. Paired evaluation and robustness checks

def read_frame(path: Path, end: str | None = None) -> pd.DataFrame:
    """Read a block-specific daily export, checking its cutoff and continuity."""
    frame = pd.read_csv(path, index_col="date", parse_dates=["date"])
    if end is not None:
        assert frame.index.max() == pd.Timestamp(end)
    assert frame.index.equals(pd.date_range(CONFIG.data_start, frame.index[-1]))
    np.testing.assert_allclose(np.log1p(frame.orders), frame.log_orders)
    frame.index.freq = "D"
    return frame


def score_pair(pair: dict[str, pd.DataFrame], scale: float, block: str, out: Path) -> pd.DataFrame:
    """Save paired scores and the test breakdowns by horizon and day type."""
    base, improved = pair["ARIMA"], pair["SARIMAX"]
    pd.testing.assert_frame_equal(base[["date", "origin", "h", "actual"]],
                                  improved[["date", "origin", "h", "actual"]])
    summary = evaluate_models(pair, scale)
    for i, row in summary.iterrows():
        fits = pair[row.model].drop_duplicates("origin")
        summary.loc[i, "origins"] = len(fits)
        summary.loc[i, "not_converged"] = (~fits.converged).sum()
        summary.loc[i, "mean_fit_seconds"] = fits.fit_seconds.mean()
        summary.loc[i, "scale"] = scale
    summary.to_csv(out / f"{block}_metrics.csv", index=False)
    if block == "test":
        for col in ["h", "day_type"]:
            evaluate_models(pair, scale, by=col).to_csv(out / f"test_by_{col}.csv", index=False)
    return summary.set_index("model")


def overlay_pair(frame: pd.DataFrame, pair: dict[str, pd.DataFrame], zoom: bool = False) -> plt.Figure:
    """Compare actuals and forecasts, with legends above the peaks."""
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    wf = white_friday(2017)
    window = dict(start=wf-pd.Timedelta(days=14), end=wf+pd.Timedelta(days=10)) if zoom else {}
    cal = build_calendar(frame.index)
    for ax, log in zip(axes, (False, True)):
        plot_forecast_overlay(frame, pair, cal, "SARIMAX", ax=ax, log=log, legend=None, **window)
    axes[0].set_xlabel("")
    title = "White Friday 2017" if zoom else "Rolling forecasts on the test period"
    fig.suptitle(title + " | Daily order intake", fontsize=14)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945),
               ncol=5, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return fig


def tune_sarimax(pre: pd.DataFrame, d: int, out: Path) -> tuple[ModelSpec, pd.DataFrame, pd.DataFrame]:
    """Rank training-AIC winners for three weekly settings on validation only.

    Prefer configurations converging at every origin, then lower MASE. If
    none converges throughout, minimize failed origins before comparing MASE.
    """
    assert pre.index.max() == pd.Timestamp(CONFIG.valid_end)
    train = pre.loc[:CONFIG.valid_train_end]
    scale = mase_scale(train.orders)
    grids, rows, runs = [], [], []
    for weekly in CONFIG.weekly_grid:
        spec, grid = select_orders(train.log_orders, "SARIMAX", d, CONFIG.valid_train_end, weekly)
        grids.append(grid)
        forecasts = rolling_forecast(spec, pre, CONFIG.valid_start, CONFIG.valid_end)
        scores = evaluate(forecasts, scale).iloc[0]
        days = evaluate(forecasts, scale, by="day_type").set_index("day_type")
        failed = int((~forecasts.drop_duplicates("origin").converged).sum())
        rows.append(dict(**asdict(spec), specification=spec.describe(), failed=failed,
                         train_AIC=grid.loc[grid.selected, "aic"].item(), MASE=scores.MASE,
                         RMSLE=scores.RMSLE, IS95=scores.IS95, event_MAE=days.loc["calendar event", "MAE"],
                         ordinary_MAE=days.loc["ordinary", "MAE"]))
        runs.append((spec, forecasts))
    pd.concat(grids, ignore_index=True).to_csv(out / "aic_validation_SARIMAX.csv", index=False)
    ranked = pd.DataFrame(rows).sort_values(["failed", "MASE", "train_AIC"])
    winner = ranked.index[0]
    ranked["selected"] = ranked.index == winner
    ranked.to_csv(out / "sarimax_tuning.csv", index=False)
    spec, forecasts = runs[winner]
    return spec, forecasts, ranked.reset_index(drop=True)


def calendar_effects(fit: SARIMAXResultsWrapper, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Report regression multipliers, conditional Wald intervals and training support."""
    coefs = coefficient_table(fit)
    effects = coefs.loc[coefs.term_type == "regressor"].copy()
    features = build_calendar(dates)
    effects["days"] = features[effects.index].sum().astype(int)
    effects["windows"] = event_table(features).groupby("event").size()
    return effects


def plot_calendar_effects(effects: pd.DataFrame) -> plt.Figure:
    """Display estimated effects with training support. A singleton has no replication."""
    fig, ax = plt.subplots(figsize=(10, 4.4))
    positions = np.arange(len(effects))
    ax.axvline(1, color="0.45", ls="--", lw=1)
    means = effects.exp_coef
    ax.errorbar(means, positions, xerr=[means-effects.exp_ci_low, effects.exp_ci_high-means],
                color=MODEL_COLORS["SARIMAX"], fmt="o", capsize=4)
    labels = {"eid_holiday": "Eid", "national_day": "National holidays", "ashura": "Ashura",
              "wf_day": "White Friday (extra)", "wf_window": "White Friday window"}
    ax.set_yticks(positions, [f"{labels[k]}  ({r.days:.0f} days)" if r.days != 1 else
                              f"{labels[k]}  (1 day)" for k, r in effects.iterrows()])
    ax.set_xscale("log")
    ax.set_xlabel("Multiplier on orders + 1 (log scale) | Dashed line = no change")
    ax.set_title("Calendar terms at the first test origin | Approximate 95% intervals")
    ax.invert_yaxis()
    fig.tight_layout()
    return fig


def event_errors(pair: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Break out test errors by event. Count the Friday itself once inside its window."""
    rows = []
    for name, fc in pair.items():
        group = fc.event_name.fillna("").replace({"": "ordinary", "wf_window|wf_day": "wf_window"})
        for label, part in fc.groupby(group):
            rows.append(dict(model=name, group=label, days=len(part), actual=part.actual.sum(),
                             sum_of_medians=part.pred.sum(), MAE=(part.pred-part.actual).abs().mean(),
                             cov95=part.actual.between(part.lo95, part.hi95).mean()))
    return pd.DataFrame(rows)

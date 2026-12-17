"""Computation layer for the interactive factor explorer (issue #12).

Everything here is plain pandas/numpy and has no Streamlit dependency, so it can be
tested and reused from notebooks.  The regression itself is NOT re-implemented: the
fits go through ``factor_lens.linear_model`` (``fit_window``, ``apply_transform``,
``fitted_from_params``, ``nw_multi``, ``rolling_fit``, ``causal_attribution``,
``monthly_attribution``).  Only the cached outputs under ``factor_lens_local/`` are
read: nothing is downloaded and the pipeline is not rerun.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from factor_lens import linear_model as lm  # noqa: E402
from factor_lens.universe import BASKET_LABELS, BASKET_MIN_MEMBERS  # noqa: E402

BASE = Path(os.environ.get("FACTOR_LENS_LOCAL", ROOT / "factor_lens_local"))

AI_LAYERS = list(BASKET_LABELS)
TIER_ORDER = {"distant": 0, "adjacent": 1, "close": 2}
DEFAULT_PRESET = lm.PRIMARY_MODEL


@dataclass(frozen=True)
class PreparedData:
    F_raw: pd.DataFrame
    F_neu: pd.DataFrame
    rx: pd.DataFrame
    baskets: pd.DataFrame
    rf: pd.Series
    members: pd.DataFrame
    catalog: pd.DataFrame
    universe: pd.DataFrame
    targets: pd.DataFrame
    factor_table: pd.DataFrame
    ladder: tuple[str, ...]
    factor_root: Path
    model_root: Path

    def __post_init__(self):
        for name in ("F_raw", "F_neu", "rx", "baskets"):
            _validate_panel(getattr(self, name), name)
        if not isinstance(self.rf, pd.Series) or not isinstance(self.rf.index, pd.DatetimeIndex):
            raise TypeError("PreparedData.rf must be a Series with a DatetimeIndex.")
        if not self.rf.index.is_monotonic_increasing or self.rf.index.has_duplicates:
            raise ValueError("PreparedData.rf index must be sorted and unique.")
        if "target" not in self.targets or "name" not in self.catalog:
            raise ValueError("PreparedData target and factor catalogs are missing required columns.")
        if self.targets["target"].duplicated().any():
            raise ValueError("PreparedData.targets must contain unique target names.")
        if self.catalog["name"].duplicated().any():
            raise ValueError("PreparedData.catalog must contain unique factor names.")


def _validate_panel(panel: pd.DataFrame, name: str) -> None:
    if not isinstance(panel, pd.DataFrame):
        raise TypeError(f"PreparedData.{name} must be a DataFrame.")
    if not isinstance(panel.index, pd.DatetimeIndex):
        raise TypeError(f"PreparedData.{name} must have a DatetimeIndex.")
    if not panel.index.is_monotonic_increasing or panel.index.has_duplicates:
        raise ValueError(f"PreparedData.{name} index must be sorted and unique.")
    if panel.columns.has_duplicates:
        raise ValueError(f"PreparedData.{name} must not contain duplicate columns.")


# ----------------------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------------------
def load_data(base: Path | None = None) -> PreparedData:
    """Load, align, and validate cached pipeline inputs for one explorer session."""
    root = Path(base or BASE)
    clean_root = root / "clean" / f"{lm.CLEAN_VERSION}__{lm.RAW_VERSION}"
    factor_root = root / "factors" / f"{lm.FACTOR_VERSION}__{lm.CLEAN_VERSION}__{lm.RAW_VERSION}"
    model_root = root / "models" / f"{lm.MODEL_VERSION}__{lm.FACTOR_VERSION}__{lm.CLEAN_VERSION}__{lm.RAW_VERSION}"
    inp = lm.load_inputs(root)

    Fn = pd.read_parquet(factor_root / "factors_neutral.parquet")
    Fn.index = pd.DatetimeIndex(Fn.index)
    Fn = Fn.sort_index()
    catalog = pd.read_csv(factor_root / "factor_catalog.csv")
    universe = pd.read_parquet(clean_root / "universe_clean.parquet")

    Yb, kind_b, _ = lm.build_targets(inp)
    baskets = Yb.loc[:, kind_b == "basket"]

    F = inp["F"]
    idx = F.index.union(inp["rx"].index)
    aligned = dict(
        F_raw=F.reindex(idx).sort_index(),
        F_neu=Fn.reindex(idx).sort_index(),
        rx=inp["rx"].reindex(idx).sort_index(),
        baskets=baskets.reindex(idx).sort_index(),
        rf=inp["rf"].reindex(idx).ffill(limit=3).sort_index(),
    )
    target_rows = target_table(aligned["baskets"], inp["members"], universe, aligned["rx"])
    factors = factor_table(catalog, aligned["F_raw"], aligned["F_neu"])
    data = PreparedData(
        **aligned,
        members=inp["members"],
        catalog=catalog,
        universe=universe,
        targets=target_rows,
        factor_table=factors,
        ladder=tuple(ladder_stages(factor_root)),
        factor_root=factor_root,
        model_root=model_root,
    )
    return data


def target_table(
    baskets: pd.DataFrame,
    members: pd.DataFrame,
    universe: pd.DataFrame,
    rx: pd.DataFrame,
) -> pd.DataFrame:
    """One row per selectable target: baskets first, then every return series in the universe."""
    mem = members.drop_duplicates("ticker").set_index("ticker")
    layers_by_ticker = (
        members.groupby("ticker")["layer"]
        .agg(lambda values: sorted(set(values.dropna().astype(str))))
        .to_dict()
    )
    rows = []
    for b in baskets.columns:
        fixed_history = b.endswith("_fixed")
        layer_name = b[:-6] if fixed_history else b
        if layer_name in AI_LAYERS:
            basket_type = "Fixed-history layer" if fixed_history else "Dynamic layer"
            layer = layer_name
            layer_label = BASKET_LABELS[layer_name]
            minimum = BASKET_MIN_MEMBERS[layer_name]
            if fixed_history:
                description = (
                    f"{layer_label}: equal-weight returns for a fixed cohort whose members each "
                    "had at least 98% return coverage in the estimation window. The daily basket "
                    f"requires at least {minimum} member returns. This is a robustness cohort, "
                    "not a point-in-time historical portfolio."
                )
                name = f"{layer_label} · fixed-history cohort"
            else:
                description = (
                    f"{layer_label}: equal-weight returns of available members each day; "
                    f"at least {minimum} member returns are required. Membership may change "
                    "as data availability changes."
                )
                name = f"{layer_label} · dynamic basket"
        elif b in ("ALL", "ALL_core"):
            basket_type = "Aggregate basket"
            layer = "AI infrastructure aggregate"
            candidate_count = (
                members.loc[members["in_data"].astype(bool), "ticker"].nunique()
                if "in_data" in members
                else members["ticker"].nunique()
            )
            minimum = max(
                10,
                int(np.ceil(candidate_count * 0.5)),
            )
            if b == "ALL":
                description = (
                    "Dynamic, equal-weight aggregate of the available AI-infrastructure basket candidates. "
                    f"At least {minimum} constituent returns are required each day; the available "
                    "constituent mix can change."
                )
                name = "All AI-infrastructure candidates · dynamic"
            else:
                description = (
                    "Equal-weight aggregate restricted to constituents with at least 98% return "
                    "coverage in the estimation window. At least 10 cohort-member returns are "
                    "required each day. This fixed-history robustness cohort is not a point-in-time "
                    "historical portfolio."
                )
                name = "All AI-infrastructure candidates · fixed-history"
        elif b.startswith("ALL_core_ex"):
            basket_type = "Overlap-adjusted yardstick"
            layer = "AI infrastructure aggregate"
            model_code = b[len("ALL_core_ex_"):-len("_overlap")]
            model_name = next((key for key in lm.MODELS if key.startswith(model_code + "_")), model_code)
            description = (
                "ALL_core with basket layers held by this model's factor ETFs excluded. "
                "This reduces direct holdings overlap for a more conservative comparison; "
                "the exclusions are approximate and the yardstick is not a causal control. "
                f"Associated model: {model_name}."
            )
            name = f"Overlap-adjusted yardstick · {model_name}"
        else:
            basket_type = "Validation portfolio"
            layer = "Validation sample"
            if b == "AI_close_test":
                name = "AI-close validation portfolio"
                description = (
                    "Equal-weight portfolio of pre-declared AI-exposed companies, used for the "
                    "AI-specificity placebo check. It is a validation sample, not the broad AI basket."
                )
            elif b == "non_AI_control_test":
                name = "Non-AI control validation portfolio"
                description = (
                    "Equal-weight portfolio of pre-declared non-AI control companies, used as a "
                    "placebo comparison. It is not an AI-infrastructure investment basket."
                )
            else:
                name = b.replace("_", " ")
                description = "Validation portfolio constructed by the research pipeline."
        rows.append(dict(target=b, data_target=b, kind="basket", name=name, layer=layer,
                         sector="", group="AI baskets", basket_type=basket_type,
                         weighting="equal", description=description))
    controls = set(lm.NON_AI_CONTROL_STOCKS)
    for t in rx.columns:
        u = universe.loc[t] if t in universe.index else None
        layer = mem.at[t, "layer"] if t in mem.index else ("non_AI_control" if t in controls else "")
        sector = ""
        name = t
        etf = False
        if u is not None:
            sector = u.get("sector", "")
            if not isinstance(sector, str) or not sector.strip():
                sector = u.get("wiki_sector", "")
            sector = sector if isinstance(sector, str) else ""
            candidate_name = u.get("longName", "")
            name = candidate_name if isinstance(candidate_name, str) and candidate_name else t
            etf = isinstance(u.get("quoteType"), str) and u.get("quoteType") == "ETF"
        if t in mem.index:
            grp = "AI basket constituent"
        elif t in controls:
            grp = "Non-AI control"
        else:
            grp = "Other stock"
        target = f"{t} (stock)" if t in baskets.columns else t
        description = f"{name} individual excess-return series."
        if sector:
            description += f" Sector: {sector}."
        if t in mem.index:
            member_layers = layers_by_ticker.get(t, [])
            layer_names = [BASKET_LABELS.get(item, item.replace("_", " ")) for item in member_layers]
            layer = " / ".join(layer_names)
            description += f" Candidate member in: {', '.join(layer_names)}."
        elif t in controls:
            description += " Pre-declared non-AI control used as a comparison, not as an AI-basket holding."
        rows.append(dict(target=target, data_target=t, kind="etf" if etf else "stock", name=name,
                         layer=layer, sector=sector, group=grp, basket_type="", weighting="",
                         description=description))
    return pd.DataFrame(rows)


def factor_table(catalog: pd.DataFrame, F_raw: pd.DataFrame, F_neu: pd.DataFrame) -> pd.DataFrame:
    """The factor catalog restricted to the factors that exist in the cached factor panel."""
    cat = catalog.copy()
    cat["available_raw"] = cat["name"].isin(F_raw.columns)
    cat["available_neutral"] = cat["name"].isin(F_neu.columns) | (cat["name"] == "MKT")
    cat["tier_rank"] = cat["ai_tier"].map(TIER_ORDER)
    return cat


def ladder_stages(factor_root: Path) -> list[str]:
    """The notebook-03 ladder order (MKT first, then the stages as they were added)."""
    p = factor_root / "ladder_stages.csv"
    order = ["MKT"]
    if p.exists():
        for added in pd.read_csv(p)["added"].dropna():
            order += [f for f in str(added).split(",") if f and f not in order]
    return order


def presets(data: PreparedData) -> dict[str, list[str]]:
    out = {k: list(v) for k, v in lm.MODELS.items()}
    out["Notebook 03 ladder"] = list(data.ladder)
    return out


# ----------------------------------------------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Spec:
    target: str
    factors: tuple[str, ...]                 # ordered: orthogonalisation order (MKT should be first)
    neutral: bool = False                    # market-neutral factor versions (MKT stays raw)
    orthogonal: bool = True                  # report Gram-Schmidt (orthogonal) betas; False => classic raw OLS betas
    freq: str = "D"                          # "D" daily, "W" weekly (sum of daily excess returns / changes, Friday close)
    est: tuple[str, str] = (lm.EST_START, lm.EST_END)
    hold: tuple[str, str] = (lm.HOLD_START, lm.HOLD_END)
    window: int = lm.CFG["window"]           # rolling window, in periods of `freq`
    nw_lags: int = lm.CFG["nw_lags"]

    def __post_init__(self):
        if not isinstance(self.target, str) or not self.target.strip():
            raise ValueError("Choose a target.")
        factors = tuple(self.factors)
        if not factors or any(not isinstance(factor, str) or not factor.strip() for factor in factors):
            raise ValueError("Choose at least one factor.")
        if len(factors) != len(set(factors)):
            raise ValueError("A factor can only be selected once.")
        if "MKT" in factors and factors[0] != "MKT":
            raise ValueError("MKT must be first when selected.")
        if self.freq not in ("D", "W"):
            raise ValueError("Frequency must be daily ('D') or weekly ('W').")
        if self.window < 2:
            raise ValueError("Rolling window must be at least 2 periods.")
        if self.nw_lags < 0:
            raise ValueError("Newey-West lags cannot be negative.")
        est = _validated_date_range("estimation", self.est)
        hold = _validated_date_range("holdout", self.hold)
        if est[1] >= hold[0]:
            raise ValueError(
                "Estimation and holdout windows overlap or touch. "
                "Set the holdout start after the estimation end to preserve out-of-sample evaluation."
            )
        object.__setattr__(self, "factors", factors)
        object.__setattr__(self, "est", est)
        object.__setattr__(self, "hold", hold)

    @property
    def ann(self) -> int:
        return 252 if self.freq == "D" else 52

    @property
    def min_rows(self) -> int:
        return min(lm.CFG["min_rows"], int(0.8 * self.window)) if self.freq == "D" else max(20, int(0.8 * self.window))


def is_default(spec: Spec) -> bool:
    return (spec.factors == tuple(lm.MODELS[lm.PRIMARY_MODEL]) and not spec.neutral and spec.freq == "D"
            and spec.est == (lm.EST_START, lm.EST_END) and spec.hold == (lm.HOLD_START, lm.HOLD_END)
            and spec.window == lm.CFG["window"] and spec.nw_lags == lm.CFG["nw_lags"])


def _validated_date_range(name: str, dates: tuple[str, str]) -> tuple[str, str]:
    if len(dates) != 2:
        raise ValueError(f"{name.capitalize()} window must have a start and end date.")
    parsed = tuple(pd.Timestamp(date) for date in dates)
    if any(pd.isna(date) or date.tz is not None for date in parsed):
        raise ValueError(f"{name.capitalize()} dates must be valid timezone-naive dates.")
    if parsed[0] > parsed[1]:
        raise ValueError(f"{name.capitalize()} start must not be after its end.")
    return tuple(date.strftime("%Y-%m-%d") for date in parsed)


def _series(data: PreparedData, spec: Spec) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Factor matrix (columns in spec order), target excess return, risk-free rate at the chosen frequency."""
    if spec.neutral:
        neutral = data.F_neu.drop(columns=["MKT"], errors="ignore")
        F = pd.concat([data.F_raw[["MKT"]], neutral], axis=1)
    else:
        F = data.F_raw
    missing = [f for f in spec.factors if f not in F.columns]
    if missing:
        raise KeyError(f"factors not in the cached panel ({'neutral' if spec.neutral else 'raw'}): {missing}")
    F = F[list(spec.factors)]
    target_rows = data.targets[data.targets["target"] == spec.target]
    target = target_rows.iloc[0] if not target_rows.empty else None
    data_target = target.get("data_target", spec.target) if target is not None else spec.target
    if target is not None and target.get("kind") == "basket" and data_target in data.baskets.columns:
        y = data.baskets[data_target]
    elif data_target in data.rx.columns:
        y = data.rx[data_target]
    elif data_target in data.baskets.columns:
        y = data.baskets[data_target]
    else:
        raise KeyError(f"Target {spec.target!r} is not available in the prepared data.")
    rf = data.rf
    if spec.freq == "W":
        # Weekly: sum daily values within the week (log-return approximation; bp / dlog factors are additive anyway).
        n_f = F.notna().all(axis=1).groupby(pd.Grouper(freq="W-FRI")).sum()
        F = F.groupby(pd.Grouper(freq="W-FRI")).sum(min_count=1).where(n_f >= 3)
        n_y = y.notna().groupby(pd.Grouper(freq="W-FRI")).sum()
        y = y.groupby(pd.Grouper(freq="W-FRI")).sum(min_count=1).where(n_y >= 3)
        rf = rf.groupby(pd.Grouper(freq="W-FRI")).sum(min_count=1)
    return F, y, rf


# ----------------------------------------------------------------------------------------------------------
# static model (estimation window fit, holdout evaluation)
# ----------------------------------------------------------------------------------------------------------
def raw_from_orth(par: dict, n: int = 0) -> tuple[np.ndarray, float]:
    """Translate the orthogonal-basis coefficients of one target back to classic raw-factor betas.

    ``apply_transform`` gives z = M (x - mu) with M = (I + Phi)^-1 (unit lower triangular), so
    gamma'z = (M' gamma)'(x - mu): the raw betas are b = M' gamma and the raw intercept is ybar - b'mu.
    """
    K = par["Phi"].shape[0]
    M = np.linalg.inv(np.eye(K) + par["Phi"])
    b = M.T @ par["gamma"][n]
    return b, float(par["ybar"][n] - b @ par["mu"])


def _r_squared(actual: np.ndarray, predicted: np.ndarray, baseline: float) -> float:
    sst = float(np.sum((actual - baseline) ** 2))
    if not np.isfinite(sst) or sst <= 0:
        return np.nan
    return float(1.0 - np.sum((actual - predicted) ** 2) / sst)


def _has_variable_estimation_target(F: pd.DataFrame, y: pd.Series, min_obs: int) -> bool:
    target = y.reindex(F.index).to_numpy(float)
    complete = ~F.isna().any(axis=1).to_numpy() & np.isfinite(target)
    observed = target[complete]
    return len(observed) >= min_obs and float(np.var(observed)) > 0


def static_fit(data: PreparedData, spec: Spec) -> dict | None:
    """Single-target version of ``linear_model.static_model`` with free dates/frequency."""
    F, y, rf = _series(data, spec)
    facs = list(spec.factors)
    K = len(facs)
    Fe, Fh = F.loc[spec.est[0]:spec.est[1]], F.loc[spec.hold[0]:spec.hold[1]]
    ye_s, yh_s = y.reindex(Fe.index), y.reindex(Fh.index)
    min_obs = spec.min_rows
    if not _has_variable_estimation_target(Fe, ye_s, min_obs):
        return None
    par = lm.fit_window(Fe.to_numpy(float), ye_s.to_numpy(float)[:, None], spec.min_rows, min_obs)
    if par is None or np.isnan(par["r2"][0]):
        return None
    okE = ~Fe.isna().any(axis=1).to_numpy()
    okH = ~Fh.isna().any(axis=1).to_numpy()
    XE, XH = Fe.to_numpy(float)[okE], Fh.to_numpy(float)[okH]
    ZE = lm.apply_transform(XE, par["mu"], par["Phi"])
    ZH = lm.apply_transform(XH, par["mu"], par["Phi"])
    ye, yh = ye_s.to_numpy(float)[okE], yh_s.to_numpy(float)[okH]
    me, mh = ~np.isnan(ye), ~np.isnan(yh)

    Xz = np.column_stack([np.ones(me.sum()), ZE[me]])
    bz, sez = lm.nw_multi(ye[me], Xz, spec.nw_lags)
    Xr = np.column_stack([np.ones(me.sum()), XE[me]])
    br, ser = lm.nw_multi(ye[me], Xr, spec.nw_lags)

    fit_e, _ = lm.fitted_from_params(par, XE)
    fit_h, _ = lm.fitted_from_params(par, XH)
    n_obs = int(me.sum())
    r2 = float(par["r2"][0])
    r2_oos = r2_refit = np.nan
    gamma_h = np.full(K, np.nan)
    t_h = np.full(K, np.nan)
    if mh.sum() >= (50 if spec.freq == "D" else 15):
        r2_oos = _r_squared(yh[mh], fit_h[mh, 0], par["ybar"][0])
        Xzh = np.column_stack([np.ones(mh.sum()), ZH[mh]])
        bh, seh = lm.nw_multi(yh[mh], Xzh, spec.nw_lags)
        r2_refit = _r_squared(yh[mh], Xzh @ bh, float(yh[mh].mean()))
        gamma_h, t_h = bh[1:], (bh[1:] - bz[1:]) / np.sqrt(sez[1:] ** 2 + seh[1:] ** 2)

    b_raw, a_raw = raw_from_orth(par)
    coef = pd.DataFrame(dict(
        factor=facs, gamma=bz[1:], t_gamma=bz[1:] / sez[1:], raw_beta=br[1:], t_raw=br[1:] / ser[1:],
        effect_1sd_bp=bz[1:] * par["zsd"] * 1e4, var_share=par["share"][0], gamma_hold=gamma_h, z_shift=t_h,
    ))
    summary = dict(
        target=spec.target, n_est=n_obs, n_hold=int(mh.sum()), r2_est=r2,
        adj_r2_est=1.0 - (1.0 - r2) * (n_obs - 1) / max(n_obs - K - 1, 1),
        r2_oos_hold=r2_oos, r2_hold_refit=r2_refit,
        resid_vol_ann=float(np.sqrt(par["rvar"][0] * spec.ann)),
        total_vol_ann=float(np.std(ye[me], ddof=1) * np.sqrt(spec.ann)),
        alpha_ann=float(par["alpha"][0] * spec.ann), alpha_raw_ann=a_raw * spec.ann,
    )
    # actual vs fitted over estimation + holdout with the estimation parameters
    idx = Fe.index[okE].append(Fh.index[okH])
    actual = np.concatenate([ye, yh])
    fitted = np.concatenate([fit_e[:, 0], fit_h[:, 0]])
    path = pd.DataFrame(dict(actual=actual, fitted=fitted, resid=actual - fitted,
                             sample=["estimation"] * okE.sum() + ["holdout"] * okH.sum()), index=idx)
    return dict(summary=summary, coef=coef, par=par, path=path.dropna(subset=["actual"]), b_raw=b_raw)


def r2_only(data: PreparedData, spec: Spec) -> tuple[float, float, float]:
    """(in-sample R2, adjusted R2, holdout OOS R2) — the cheap part of ``static_fit`` used by ladders."""
    F, y, _ = _series(data, spec)
    Fe, Fh = F.loc[spec.est[0]:spec.est[1]], F.loc[spec.hold[0]:spec.hold[1]]
    if not _has_variable_estimation_target(Fe, y.reindex(Fe.index), spec.min_rows):
        return (np.nan, np.nan, np.nan)
    par = lm.fit_window(Fe.to_numpy(float), y.reindex(Fe.index).to_numpy(float)[:, None], spec.min_rows, spec.min_rows)
    if par is None or np.isnan(par["r2"][0]):
        return (np.nan, np.nan, np.nan)
    r2, n, K = float(par["r2"][0]), par["nobs"][0], len(spec.factors)
    adj = 1.0 - (1.0 - r2) * (n - 1) / max(n - K - 1, 1)
    okH = ~Fh.isna().any(axis=1).to_numpy()
    yh = y.reindex(Fh.index).to_numpy(float)[okH]
    fit_h, _ = lm.fitted_from_params(par, Fh.to_numpy(float)[okH])
    m = ~np.isnan(yh)
    oos = np.nan
    if m.sum() >= (50 if spec.freq == "D" else 15):
        oos = _r_squared(yh[m], fit_h[m, 0], par["ybar"][0])
    return r2, float(adj), float(oos)


def ladder(data: PreparedData, spec: Spec) -> pd.DataFrame:
    """R2 as factors are added one by one in the spec's order."""
    rows = []
    for k in range(1, len(spec.factors) + 1):
        sub = replace(spec, factors=spec.factors[:k])
        r2, adj, oos = r2_only(data, sub)
        rows.append(dict(k=k, added=spec.factors[k - 1], r2_est=r2, adj_r2_est=adj, r2_oos_hold=oos))
    df = pd.DataFrame(rows)
    df["delta_r2"] = df["r2_est"].diff().fillna(df["r2_est"])
    return df


def rank_by_incremental_r2(data: PreparedData, spec: Spec) -> list[str]:
    """Greedy forward ordering on the estimation window: MKT first, then whichever factor adds the most R2."""
    pool = [f for f in spec.factors if f != "MKT"]
    chosen = ["MKT"] if "MKT" in spec.factors else []
    while pool:
        best, best_r2 = pool[0], -np.inf
        for f in pool:
            r2 = r2_only(data, Spec(**{**spec.__dict__, "factors": tuple(chosen + [f])}))[0]
            if np.isfinite(r2) and r2 > best_r2:
                best, best_r2 = f, r2
        chosen.append(best)
        pool.remove(best)
    return chosen


# ----------------------------------------------------------------------------------------------------------
# collinearity
# ----------------------------------------------------------------------------------------------------------
def collinearity(data: PreparedData, spec: Spec) -> dict:
    """VIF of each raw factor and the condition number of the standardised factor matrix (estimation window)."""
    F, _, _ = _series(data, spec)
    X = F.loc[spec.est[0]:spec.est[1]].dropna()
    if len(X) < 10:
        return dict(vif=pd.DataFrame(dict(factor=list(spec.factors), VIF=1.0)), cond=1.0, corr=X.corr())
    corr = X.corr()
    variable = X.std(ddof=1) > 0
    constants = variable.index[~variable].tolist()
    active = variable.index[variable].tolist()
    vif_by_factor = pd.Series(np.inf, index=spec.factors, dtype=float)
    if len(active) == 1:
        vif_by_factor.loc[active[0]] = 1.0
        return dict(vif=vif_by_factor.rename("VIF").rename_axis("factor").reset_index(),
                    cond=np.inf if constants else 1.0, corr=corr)
    if not active:
        return dict(vif=vif_by_factor.rename("VIF").rename_axis("factor").reset_index(),
                    cond=np.inf, corr=corr)
    active_corr = corr.loc[active, active]
    try:
        vif = np.diag(np.linalg.inv(active_corr.to_numpy()))
    except np.linalg.LinAlgError:
        vif = np.full(len(active), np.inf)
    vif_by_factor.loc[active] = vif
    ev = np.linalg.eigvalsh(active_corr.to_numpy())
    cond = float(np.sqrt(ev.max() / max(ev.min(), 1e-12)))
    return dict(vif=vif_by_factor.rename("VIF").rename_axis("factor").reset_index(),
                cond=np.inf if constants else cond, corr=corr)


# ----------------------------------------------------------------------------------------------------------
# rolling model, causal attribution, risk shares
# ----------------------------------------------------------------------------------------------------------
def rolling(data: PreparedData, spec: Spec) -> dict:
    F, y, rf = _series(data, spec)
    idx = F.index
    Fv = F.to_numpy(float)
    Yv = y.reindex(idx).to_numpy(float)[:, None]
    rf_v = rf.reindex(idx).to_numpy(float)
    roll = lm.rolling_fit(Fv, Yv, spec.window, spec.min_rows, spec.min_rows)
    attr = lm.causal_attribution(Fv, Yv, roll)
    facs = list(spec.factors)
    valid = ~np.isnan(roll["r2"][:, 0])
    dates = idx[valid]

    if spec.orthogonal:
        beta = roll["gamma"][valid, 0, :]
        C = attr["C"][:, 0, :]
        alpha = attr["alpha"][:, 0]
    else:
        # raw-basis betas window by window, and the matching causal contributions b_{t-1} * x_t
        beta = np.full((valid.sum(), len(facs)), np.nan)
        b_all = np.full((len(idx), len(facs)), np.nan)
        a_all = np.full(len(idx), np.nan)
        for i in np.where(valid)[0]:
            p = dict(gamma=roll["gamma"][i], Phi=roll["Phi"][i], mu=roll["mu"][i], ybar=roll["ybar"][i])
            b_all[i], a_all[i] = raw_from_orth(p)
        beta = b_all[valid]
        C = np.full((len(idx), len(facs)), np.nan)
        alpha = np.full(len(idx), np.nan)
        C[1:] = b_all[:-1] * Fv[1:]
        alpha[1:] = a_all[:-1]
        bad = np.isnan(Fv).any(axis=1) | np.isnan(attr["C"][:, 0, :]).any(axis=1)
        C[bad], alpha[bad] = np.nan, np.nan
    fitted = alpha + C.sum(axis=1)
    resid = Yv[:, 0] - fitted
    attr_v = dict(C=C[:, None, :], alpha=alpha[:, None], fitted=fitted[:, None], resid=resid[:, None])

    betas = pd.DataFrame(beta, index=dates, columns=facs)
    r2 = pd.Series(roll["r2"][valid, 0], index=dates, name="r2")
    monthly = lm.monthly_attribution(attr_v, Yv, rf_v, idx, [spec.target], facs, None)
    # risk shares (orthogonal decomposition: they add up to R2 regardless of the beta view)
    months = pd.PeriodIndex(idx, freq="M")
    last = pd.Series(np.arange(len(idx)), index=months).groupby(level=0).max()
    risk = []
    for m, i in last.items():
        if np.isnan(roll["r2"][i, 0]):
            continue
        row = {f: roll["share"][i, 0, k] for k, f in enumerate(facs)}
        row["RESIDUAL"] = 1.0 - roll["r2"][i, 0]
        row["month"] = str(m)
        risk.append(row)
    oos_daily = pd.DataFrame(dict(actual=Yv[:, 0], fitted=fitted), index=idx).dropna()
    return dict(betas=betas, r2=r2, monthly=monthly, risk=pd.DataFrame(risk), causal=oos_daily)


def compare_scenarios(
    data: PreparedData,
    scenarios: tuple[tuple[str, Spec], ...],
) -> pd.DataFrame:
    """Fit named scenarios and return a compact, comparable metrics table."""
    if not scenarios:
        raise ValueError("Provide at least one scenario.")
    names = [name for name, _ in scenarios]
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("Scenario names must be non-empty strings.")
    names = [name.strip() for name in names]
    if len(names) != len(set(names)):
        raise ValueError("Scenario names must be non-empty and unique.")

    rows = []
    for name, spec in scenarios:
        result = static_fit(data, spec)
        if result is None:
            rows.append(dict(
                scenario=name,
                target=spec.target,
                n_factors=len(spec.factors),
                factors=" → ".join(spec.factors),
                status="insufficient observations",
            ))
            continue
        summary = result["summary"]
        rows.append(dict(
            scenario=name,
            target=spec.target,
            n_factors=len(spec.factors),
            factors=" → ".join(spec.factors),
            status="fit",
            r2_est=summary["r2_est"],
            adj_r2_est=summary["adj_r2_est"],
            r2_oos_hold=summary["r2_oos_hold"],
            r2_hold_refit=summary["r2_hold_refit"],
            resid_vol_ann=summary["resid_vol_ann"],
            alpha_ann=summary["alpha_ann"],
        ))

    table = pd.DataFrame(rows)
    metric_columns = (
        "r2_est",
        "adj_r2_est",
        "r2_oos_hold",
        "r2_hold_refit",
        "resid_vol_ann",
        "alpha_ann",
    )
    for column in metric_columns:
        if column not in table:
            table[column] = np.nan
    table["delta_oos_vs_first"] = table["r2_oos_hold"] - table["r2_oos_hold"].iloc[0]
    return table


def residual_diagnostics(result: dict, max_lags: int = 10) -> pd.DataFrame:
    """Summarize estimation-window residual checks for one static fit."""
    if max_lags < 1:
        raise ValueError("At least one residual-test lag is required.")
    residuals = result["path"].loc[lambda frame: frame["sample"] == "estimation", "resid"].dropna().to_numpy(float)
    if len(residuals) < 30:
        return pd.DataFrame([{
            "diagnostic": "Residual tests",
            "statistic": np.nan,
            "p_value": np.nan,
            "observations": len(residuals),
            "note": "At least 30 estimation residuals are required.",
        }])

    lags = min(max_lags, max(1, len(residuals) // 5))
    nonconstant = float(np.var(residuals)) > 0
    rows = [{
        "diagnostic": "Durbin-Watson",
        "statistic": lm.durbin_watson(residuals) if nonconstant else np.nan,
        "p_value": np.nan,
        "observations": len(residuals),
        "note": "Near 2 indicates little first-order residual autocorrelation.",
    }]
    if nonconstant:
        lb_stat, lb_p = lm.ljung_box(residuals, lags)
        rows.append({
            "diagnostic": f"Ljung-Box (lag {lags})",
            "statistic": lb_stat,
            "p_value": lb_p,
            "observations": len(residuals),
            "note": "Small p-value suggests residual autocorrelation.",
        })
        if float(np.var(residuals ** 2)) > 0:
            arch_stat, arch_p = lm.arch_lm(residuals, lags)
            rows.append({
                "diagnostic": f"ARCH LM (lag {lags})",
                "statistic": arch_stat,
                "p_value": arch_p,
                "observations": len(residuals),
                "note": "Small p-value suggests time-varying residual variance.",
            })
    jb = lm.stats.jarque_bera(residuals)
    rows.append({
        "diagnostic": "Jarque-Bera",
        "statistic": float(jb.statistic),
        "p_value": float(jb.pvalue),
        "observations": len(residuals),
        "note": "Small p-value indicates non-normal residuals.",
    })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------
# reproduction check against factor_lens_local/models
# ----------------------------------------------------------------------------------------------------------
def check_against_cache(data: PreparedData, targets: list[str] | None = None, tol: float = 1e-6) -> pd.DataFrame:
    """Re-fit the default (primary-model, static) spec and compare with the cached notebook-04 tables."""
    fit_c = pd.read_parquet(data.model_root / "static_fit.parquet").set_index("target")
    coef_c = pd.read_parquet(data.model_root / "static_coef.parquet")
    rows = []
    for t in targets or list(fit_c.index):
        res = static_fit(data, Spec(target=t, factors=tuple(lm.MODELS[lm.PRIMARY_MODEL])))
        if res is None:
            rows.append(dict(target=t, ok=False, max_abs_diff=np.nan, note="no fit"))
            continue
        s = res["summary"]
        diffs = [abs(s[c] - fit_c.at[t, c]) for c in ("r2_est", "adj_r2_est", "r2_oos_hold", "r2_hold_refit", "resid_vol_ann", "alpha_ann")
                 if not (np.isnan(s[c]) and np.isnan(fit_c.at[t, c]))]
        cc = coef_c[coef_c["target"] == t].set_index("factor")
        mine = res["coef"].set_index("factor")
        for c in ("gamma", "t_gamma", "raw_beta", "t_raw", "effect_1sd_bp", "var_share"):
            d = (mine[c] - cc[c].reindex(mine.index)).abs()
            scale = cc[c].reindex(mine.index).abs().clip(lower=1.0)
            diffs.append(float((d / scale).max()))
        mx = float(np.nanmax(diffs))
        rows.append(dict(target=t, ok=bool(mx < tol), max_abs_diff=mx, note=""))
    return pd.DataFrame(rows)

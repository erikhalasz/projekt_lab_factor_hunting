"""Interactive factor explorer (issue #12).

Run from the repository root:

    streamlit run app/factor_explorer.py

Pick a stock or basket, choose which factors go into the model and in which order, and see
fit, betas, ladder, rolling exposures, actual-vs-fitted and P&L attribution update.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as E  # noqa: E402

st.set_page_config(page_title="Factor Explorer", page_icon="📈", layout="wide")

TIER_BADGE = {"distant": "AI-distant", "adjacent": "AI-adjacent", "close": "AI-close"}
TIER_COLOR = {"distant": "#7f8c9a", "adjacent": "#e0a030", "close": "#d0453b"}
COLLINEAR_VIF, COLLINEAR_COND = 10.0, 30.0

PRESET_LABELS = {
    "M0_market_only": "Market baseline · MKT only",
    "M1_non_AI": "Broad risk · macro and style",
    "M2_plus_adjacent": "AI infrastructure · add power and grid",
    "M3_plus_AI_close": "Full AI lens · complete project model",
    "Notebook 03 ladder": "Research ladder · notebook 03",
}
PRESET_DESCRIPTIONS = {
    "M0_market_only": (
        "Benchmark: market excess return only. Use this to see whether additional factors "
        "explain returns beyond broad equity-market exposure."
    ),
    "M1_non_AI": (
        "Broad-risk model: market, long rates, US dollar, oil, and low volatility. "
        "It tests macro and style exposures without AI-infrastructure factors."
    ),
    "M2_plus_adjacent": (
        "Adds power generation, grid/electrical equipment, and uranium to broad risk. "
        "Use it to test the AI build-out's energy and infrastructure linkages."
    ),
    "M3_plus_AI_close": (
        "Project's primary specification: broad risk plus power/grid/uranium and "
        "semiconductors, software/cloud, robotics, and momentum. A larger fit is not "
        "proof of causality; compare its holdout results with simpler baselines."
    ),
    "Notebook 03 ladder": (
        "Exploratory factor order from the notebook-03 ladder. This is not one of the "
        "four pre-declared M0–M3 specifications; use it to inspect a staged expansion."
    ),
}
BASKET_TYPE_LABELS = {
    "Dynamic layer": "Layer baskets · dynamic membership",
    "Fixed-history layer": "Layer baskets · fixed-history cohort",
    "Aggregate basket": "AI-wide aggregates",
    "Overlap-adjusted yardstick": "Overlap-adjusted comparisons",
    "Validation portfolio": "Placebo / validation portfolios",
}
BASKET_TYPE_DESCRIPTIONS = {
    "Dynamic layer": (
        "Equal-weight layer baskets use available members each day and require the "
        "layer's minimum member count; membership can change with data availability."
    ),
    "Fixed-history layer": (
        "Fixed-history cohorts require at least 98% return coverage per included member "
        "during estimation. Useful for robustness, but not point-in-time portfolios."
    ),
    "Aggregate basket": (
        "AI-wide dynamic and fixed-history aggregates. ALL is dynamic; ALL_core uses "
        "the fixed estimation-history cohort."
    ),
    "Overlap-adjusted yardstick": (
        "ALL_core less layers associated with a model's factor ETF holdings. Exclusions "
        "are approximate, so these are overlap-reduced comparisons, not causal controls."
    ),
    "Validation portfolio": (
        "Pre-declared AI-close and non-AI control portfolios used for a placebo-style "
        "specificity check; they are validation samples, not investment recommendations."
    ),
}
TARGET_GROUP_DESCRIPTIONS = {
    "AI baskets": "Diversified layer, aggregate, overlap-adjusted, and validation portfolios.",
    "AI basket constituent": "Individual stocks included in one or more AI-infrastructure candidate layers.",
    "Non-AI control": "Pre-declared individual stocks from unrelated sectors, used as placebo comparisons.",
    "Other stock": "Universe stocks outside the AI-basket candidate lists and pre-declared controls.",
    "ETF": "Individual ETF return series available in the prepared target panel.",
}
TARGET_GROUP_LABELS = {
    "AI baskets": "AI basket portfolios",
    "AI basket constituent": "AI basket stocks",
    "Non-AI control": "Non-AI control stocks",
    "Other stock": "Other individual stocks",
    "ETF": "ETFs",
    "All available targets": "All available targets",
}


# ----------------------------------------------------------------------------------------------------------
# cached computations (keyed by the frozen Spec, so toggling back and forth is instant)
# ----------------------------------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading cached pipeline outputs from factor_lens_local/ ...")
def data() -> E.PreparedData:
    return E.load_data()


@st.cache_data(show_spinner=False, max_entries=512)
def static_fit(spec: E.Spec):
    res = E.static_fit(data(), spec)
    if res is None:
        return None
    return {k: v for k, v in res.items() if k != "par"}


@st.cache_data(show_spinner=False, max_entries=128)
def ladder(spec: E.Spec):
    return E.ladder(data(), spec)


@st.cache_data(show_spinner=False, max_entries=128)
def ranked(spec: E.Spec):
    return E.rank_by_incremental_r2(data(), spec)


@st.cache_data(show_spinner=False, max_entries=24)
def rolling(spec: E.Spec):
    return E.rolling(data(), spec)


@st.cache_data(show_spinner=False, max_entries=256)
def collinearity(spec: E.Spec):
    return E.collinearity(data(), spec)


@st.cache_data(show_spinner="Re-fitting the default model for every cached target ...")
def reproduction_check():
    return E.check_against_cache(data())


@st.cache_data(show_spinner=False, max_entries=32)
def compare_results(scenarios: tuple[tuple[str, E.Spec], ...]):
    return E.compare_scenarios(data(), scenarios)


D = data()
TARGETS = D.targets
FT = D.factor_table
PRESETS = E.presets(D)


def fmt(x, p=3, pct=False):
    if x is None or pd.isna(x):
        return "–"
    return f"{x:.1%}" if pct else f"{x:.{p}f}"


def _label(r) -> str:
    s = r.name if r.kind == "basket" and r.name else r.target
    if r.kind != "basket" and r.name and r.name != r.target:
        s = f"{r.target} · {str(r.name)[:38]}"
    tag = r.layer or r.sector
    return s + (f"  [{tag}]" if tag and r.kind != "basket" else "")


LABELS = {r.target: _label(r) for r in TARGETS.itertuples()}


def target_label(t: str) -> str:
    return LABELS.get(t, t)


# ----------------------------------------------------------------------------------------------------------
# primary setup
# ----------------------------------------------------------------------------------------------------------
def target_picker(key: str, default: str = "ALL_core") -> str:
    scopes = {
        "AI baskets": TARGETS["kind"] == "basket",
        "AI basket constituent": TARGETS["group"] == "AI basket constituent",
        "Non-AI control": TARGETS["group"] == "Non-AI control",
        "Other stock": TARGETS["group"] == "Other stock",
        "ETF": TARGETS["kind"] == "etf",
        "All available targets": pd.Series(True, index=TARGETS.index),
    }
    available_scopes = [
        scope for scope, mask in scopes.items() if mask.any()
    ]
    scope = st.selectbox(
        "Target group",
        available_scopes,
        format_func=lambda value: TARGET_GROUP_LABELS.get(value, value),
        key=f"{key}_scope",
    )
    st.caption(TARGET_GROUP_DESCRIPTIONS.get(scope, "All target types currently available in the prepared data."))
    pool = TARGETS[scopes[scope]]
    if scope == "AI baskets":
        available_types = pool["basket_type"].dropna().unique().tolist()
        basket_types = ["All basket types"] + [
            label for label in BASKET_TYPE_LABELS
            if label in available_types
        ]
        basket_type = st.selectbox(
            "Basket type",
            basket_types,
            format_func=lambda value: value if value == "All basket types" else BASKET_TYPE_LABELS[value],
            key=f"{key}_basket_type",
        )
        if basket_type != "All basket types":
            pool = pool[pool["basket_type"] == basket_type]
            st.caption(BASKET_TYPE_DESCRIPTIONS[basket_type])
    elif scope in ("AI basket constituent", "Other stock"):
        sectors = sorted(s for s in pool["sector"].unique() if s)
        if sectors:
            pick = st.multiselect("Filter by sector", sectors, key=f"{key}_sectors", placeholder="All sectors")
            if pick:
                pool = pool[pool["sector"].isin(pick)]
    options = pool["target"].tolist()
    if not options:
        st.info("No targets match these filters.")
        st.stop()
    idx = options.index(default) if default in options else 0
    selected = st.selectbox(
        f"Target · {len(options)} available",
        options,
        index=idx,
        format_func=target_label,
        key=f"{key}_target",
        help="Open the list and type a ticker or company name to search.",
    )
    description = TARGETS.loc[TARGETS["target"] == selected, "description"]
    if not description.empty:
        st.caption(description.iloc[0])
    return selected


def factor_picker(neutral: bool, preset: str) -> list[str]:
    """Edit a compact, searchable factor checklist and its orthogonalisation order."""
    avail_col = "available_neutral" if neutral else "available_raw"
    if "factor_editor_df" not in st.session_state or st.session_state.get("_preset_applied") != preset:
        chosen = PRESETS.get(preset, PRESETS[E.DEFAULT_PRESET])
        if preset != "Custom (keep current)" or "factor_editor_df" not in st.session_state:
            df = FT[["name", "bucket", "ai_tier", "story", avail_col]].rename(columns={"name": "factor", avail_col: "available"})
            df["use"] = df["factor"].isin(chosen)
            df["order"] = [chosen.index(f) + 1 if f in chosen else None for f in df["factor"]]
            df["tier"] = df["ai_tier"].map(TIER_BADGE)
            df = df.sort_values(["use", "order", "ai_tier", "bucket"], ascending=[False, True, True, True], na_position="last")
            st.session_state["factor_editor_df"] = df[["use", "order", "factor", "tier", "bucket", "story", "available"]].reset_index(drop=True)
            st.session_state["editor_ver"] = st.session_state.get("editor_ver", 0) + 1
        st.session_state["_preset_applied"] = preset

    base = st.session_state["factor_editor_df"].copy()
    base["available"] = base["factor"].map(FT.set_index("name")[avail_col])
    show_all = st.checkbox("Show unselected factors", value=False, key="show_unselected_factors")
    search = st.text_input("Find factors", placeholder="Factor, bucket, or description")
    buckets = ["All buckets"] + sorted(base["bucket"].dropna().unique())
    bucket = st.selectbox("Factor bucket", buckets, key="factor_bucket")
    visible = base["use"].astype(bool) | show_all
    view = base[visible].copy()
    if bucket != "All buckets":
        view = view[view["bucket"] == bucket]
    if search.strip():
        term = search.strip().casefold()
        text = view[["factor", "bucket", "story"]].fillna("").astype(str).agg(" ".join, axis=1)
        view = view[text.str.casefold().str.contains(term, regex=False)]
    view = view[["use", "order", "factor", "tier", "bucket", "available"]]
    editor_key = f"factor_editor_{st.session_state['editor_ver']}_{hash(tuple(view['factor']))}"
    edited = st.data_editor(
        view,
        key=editor_key,
        hide_index=True,
        width="stretch",
        height=min(36 * (len(view) + 1), 340),
        column_config={
            "use": st.column_config.CheckboxColumn("✓", width="small"),
            "order": st.column_config.NumberColumn("Order", min_value=1, max_value=99, step=1, width="small",
                                                   help="Gram–Schmidt order: earlier factors are removed from later ones. Edit to reorder."),
            "factor": st.column_config.TextColumn("Factor", disabled=True, width="small"),
            "tier": st.column_config.TextColumn("Tier", disabled=True, width="small"),
            "bucket": st.column_config.TextColumn("Bucket", disabled=True),
            "available": st.column_config.CheckboxColumn("In data", disabled=True, width="small",
                                                         help="Factors dropped as ineligible in notebook 03 are not in the cached panel."),
        },
    )
    merged = base.set_index("factor")
    merged.update(edited.set_index("factor")[["use", "order"]])
    st.session_state["factor_editor_df"] = merged.reset_index()
    sel = merged[merged["use"].astype(bool)].reset_index()
    unavailable = sel.loc[~sel["available"].astype(bool), "factor"].tolist()
    if unavailable:
        st.caption(f"⚠️ Not in the cached {'neutral' if neutral else 'raw'} panel, skipped: {', '.join(unavailable)}")
    sel = sel[sel["available"].astype(bool)]
    sel["order"] = pd.to_numeric(sel["order"], errors="coerce").fillna(999)
    order = sel.sort_values(["order"], kind="stable")["factor"].tolist()
    if "MKT" in order:                         # MKT enters raw and first, as in notebooks 03b/04
        order = ["MKT"] + [f for f in order if f != "MKT"]
    with st.popover("Explain selected factors"):
        descriptions = sel[["factor", "bucket", "story"]].rename(
            columns={"factor": "Factor", "bucket": "Bucket", "story": "What it measures"}
        )
        st.dataframe(descriptions, hide_index=True, width="stretch")
    return order


st.title("Factor Explorer")
st.caption("Explore one target and model at a time; advanced analyses run when requested.")

with st.container(border=True):
    target_col, preset_col = st.columns([2, 1])
    with target_col:
        target = target_picker("A")
    with preset_col:
        preset_options = list(PRESETS) + ["Custom (keep current)"]
        preset = st.selectbox(
            "Model preset",
            preset_options,
            index=preset_options.index(E.DEFAULT_PRESET),
            key="preset",
            format_func=lambda value: (
                "Custom · keep current selections"
                if value == "Custom (keep current)"
                else PRESET_LABELS.get(value, value)
            ),
        )
        if preset == "Custom (keep current)":
            st.caption("Keep the current factor checklist and order; edit them below.")
        else:
            st.caption(PRESET_DESCRIPTIONS[preset])

with st.expander("Advanced model settings", expanded=False):
    setting_cols = st.columns(3)
    with setting_cols[0]:
        neutral = st.toggle(
            "Market-neutral factors",
            value=False,
            help="Remove each factor's market beta; MKT itself stays raw.",
        )
        orthogonal = st.toggle(
            "Orthogonal betas",
            value=True,
            help="Earlier factors are removed from later factors. R² is unchanged.",
        )
        freq = st.radio("Return frequency", ["Daily", "Weekly"], horizontal=True)
    fcode = "D" if freq == "Daily" else "W"
    with setting_cols[1]:
        est0 = st.date_input("Estimation start", pd.Timestamp(E.lm.EST_START))
        est1 = st.date_input("Estimation end", pd.Timestamp(E.lm.EST_END))
        hol0 = st.date_input("Holdout start", pd.Timestamp(E.lm.HOLD_START))
        hol1 = st.date_input("Holdout end", pd.Timestamp(E.lm.HOLD_END))
    with setting_cols[2]:
        win_default = 252 if fcode == "D" else 52
        window = st.slider(
            "Rolling window (periods)",
            60 if fcode == "D" else 26,
            756 if fcode == "D" else 156,
            win_default,
            step=21 if fcode == "D" else 4,
            key=f"rolling_window_{fcode}",
        )
        nw = st.number_input(
            "Newey–West lags",
            0,
            20,
            5 if fcode == "D" else 2,
            key=f"nw_lags_{fcode}",
        )

default_factors = PRESETS.get(preset, PRESETS[E.DEFAULT_PRESET])
try:
    base_spec = E.Spec(
        target=target,
        factors=tuple(default_factors),
        neutral=neutral,
        orthogonal=orthogonal,
        freq=fcode,
        est=(str(est0), str(est1)),
        hold=(str(hol0), str(hol1)),
        window=int(window),
        nw_lags=int(nw),
    )
except (TypeError, ValueError) as exc:
    st.error(str(exc))
    st.stop()

with st.expander("Factors and order", expanded=False):
    chosen = factor_picker(neutral, preset)
    if not chosen:
        st.info("Select at least one available factor.")
        st.stop()
    base_spec = replace(base_spec, factors=tuple(chosen))
    order_mode = st.radio(
        "Factor order",
        ["Chosen order", "Ranked by incremental R²"],
        horizontal=True,
        help="Ranking greedily orders factors by their in-estimation-window incremental R².",
    )
    full_order = chosen if order_mode == "Chosen order" else ranked(base_spec)
    k = st.slider("Factors in model", 1, len(full_order), len(full_order))
    factors = full_order[:k]
    st.caption(" → ".join(factors))
    if len(full_order) > k:
        st.caption("Omitted: " + ", ".join(full_order[k:]))
    spec = replace(base_spec, factors=tuple(factors))

res = static_fit(spec)
if res is None:
    st.error("Not enough complete observations for this target, factor set, and estimation window.")
    st.stop()
S, coef = res["summary"], res["coef"].copy()
beta_col, t_col = ("gamma", "t_gamma") if orthogonal else ("raw_beta", "t_raw")

# ----------------------------------------------------------------------------------------------------------
# headline
# ----------------------------------------------------------------------------------------------------------
st.divider()
st.subheader(target_label(target))
headline = st.columns(4)
headline[0].metric("Holdout R² · OOS", fmt(S["r2_oos_hold"]), help="Uses estimation-window coefficients.")
headline[1].metric("R² · estimation", fmt(S["r2_est"]))
headline[2].metric("Residual volatility", fmt(S["resid_vol_ann"], 3, pct=True))
headline[3].metric("Annual alpha", fmt(S["alpha_ann"] if orthogonal else S["alpha_raw_ann"], 3, pct=True))
if E.is_default(spec) and spec.target in set(pd.read_parquet(D.model_root / "static_fit.parquet")["target"]):
    st.caption("Default model setup matches the cached notebook results.")

workspace = st.radio(
    "Workspace",
    ["Overview", "Drivers", "Stability & diagnostics", "Compare"],
    horizontal=True,
    key="workspace",
)


def requested_rolling(current_spec: E.Spec, button_key: str):
    if st.button("Run rolling analysis", key=button_key):
        st.session_state["rolling_spec"] = current_spec
    requested_spec = st.session_state.get("rolling_spec")
    if requested_spec != current_spec:
        if requested_spec is not None:
            st.info("The model settings changed. Run rolling analysis again to refresh these results.")
        return None
    with st.spinner("Calculating rolling fits and attribution …"):
        return rolling(current_spec)


# ---- Overview ------------------------------------------------------------------------------------------------
if workspace == "Overview":
    st.markdown("#### Actual vs. fitted")
    path = res["path"]
    cumulative = path[["actual", "fitted"]].cumsum()
    fig = px.line(cumulative, title="Cumulative excess return · static estimation coefficients")
    fig.add_vrect(x0=spec.hold[0], x1=spec.hold[1], fillcolor="orange", opacity=0.1, line_width=0,
                  annotation_text="holdout")
    fig.update_layout(height=390, yaxis_tickformat=".0%", xaxis_title=None, legend_title=None)
    st.plotly_chart(fig, width="stretch")
    st.caption(
        f"Adjusted R² {fmt(S['adj_r2_est'])} · refitted holdout R² {fmt(S['r2_hold_refit'])} · "
        f"{len(factors)} factors · {freq.lower()} returns"
    )

    st.markdown("#### Monthly attribution")
    ro = requested_rolling(spec, "overview_rolling")
    if ro is not None and not ro["monthly"].empty:
        latest = ro["monthly"].iloc[-1]
        components = ["RF", "ALPHA"] + factors + ["RESIDUAL"]
        details = pd.DataFrame({
            "component": components,
            "contribution": [latest.get(component, np.nan) for component in components],
        })
        details = details.dropna().sort_values("contribution", key=lambda col: col.abs(), ascending=False).head(6)
        st.caption(f"Latest month: {latest['month']} · contributions add to {latest['total_return']:.2%}")
        st.dataframe(
            details.style.format({"contribution": "{:+.2%}"}),
            hide_index=True,
            width="stretch",
        )
    else:
        st.caption("Run rolling analysis to calculate causal monthly attribution.")

# ---- Drivers -------------------------------------------------------------------------------------------------
elif workspace == "Drivers":
    coef["tier"] = coef["factor"].map(FT.set_index("name")["ai_tier"])
    coef["sig"] = np.where(coef[t_col].abs() > 2, "|t| > 2", "|t| ≤ 2")
    left, right = st.columns([3, 2])
    with left:
        fig = px.bar(coef, x="factor", y=beta_col, color="tier", color_discrete_map=TIER_COLOR, pattern_shape="sig",
                     pattern_shape_map={"|t| > 2": "", "|t| ≤ 2": "/"}, hover_data={t_col: ":.2f", "effect_1sd_bp": ":.1f"},
                     title=("Orthogonal betas (γ)" if orthogonal else "Raw OLS betas") + " — hatched = not significant (NW)")
        fig.update_layout(height=420, xaxis_title=None, yaxis_title="beta", legend_title=None)
        st.plotly_chart(fig, width="stretch")
        st.caption("bp effect of a 1σ move of each orthogonal factor puts betas of factors in different units on one scale:")
        fig = px.bar(coef, x="factor", y="effect_1sd_bp", color="tier", color_discrete_map=TIER_COLOR)
        fig.update_layout(height=280, xaxis_title=None, yaxis_title="bp / day per 1σ", showlegend=False, margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
    with right:
        show = coef[["factor", "tier", beta_col, t_col, "effect_1sd_bp", "var_share", "gamma_hold", "z_shift"]].rename(columns={
            beta_col: "beta", t_col: "t (NW)", "effect_1sd_bp": "1σ effect (bp)", "var_share": "variance share",
            "gamma_hold": "γ holdout", "z_shift": "shift z"})
        st.dataframe(show.style.format({"beta": "{:.4f}", "t (NW)": "{:.2f}", "1σ effect (bp)": "{:.1f}", "variance share": "{:.1%}",
                                        "γ holdout": "{:.4f}", "shift z": "{:.2f}"})
                     .background_gradient(subset=["t (NW)"], cmap="RdBu_r", vmin=-6, vmax=6), hide_index=True, width="stretch", height=480)
        st.caption("Variance shares and the holdout shift test are on the orthogonal basis. |shift z| > 2 flags a beta that changed "
                   "between estimation and holdout.")

    st.markdown("#### Factor ladder")
    lad = ladder(replace(spec, factors=tuple(full_order)))
    fig = go.Figure()
    fig.add_bar(x=lad["added"], y=lad["delta_r2"], name="ΔR² (estimation)", marker_color="#b9c6d6", yaxis="y2")
    fig.add_scatter(x=lad["added"], y=lad["r2_est"], name="R² estimation", mode="lines+markers")
    fig.add_scatter(x=lad["added"], y=lad["adj_r2_est"], name="adj. R²", mode="lines", line=dict(dash="dot"))
    fig.add_scatter(x=lad["added"], y=lad["r2_oos_hold"], name="holdout R² (OOS)", mode="lines+markers")
    fig.add_vline(x=k - 1, line_dash="dash", line_color="grey", annotation_text="slider")
    fig.update_layout(height=460, title=f"R² as factors are added ({order_mode.lower()})", xaxis_title="factor added",
                      yaxis=dict(title="R²"), yaxis2=dict(title="ΔR²", overlaying="y", side="right", showgrid=False),
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(lad.style.format({c: "{:.4f}" for c in ["r2_est", "adj_r2_est", "r2_oos_hold", "delta_r2"]}), hide_index=True)

# ---- Stability & diagnostics --------------------------------------------------------------------------------
elif workspace == "Stability & diagnostics":
    col = collinearity(spec)
    vif = col["vif"].set_index("factor")["VIF"]
    first, second = st.columns([3, 2])
    with first:
        fig = px.imshow(
            col["corr"],
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title=f"{'Market-neutral' if neutral else 'Raw'} factor correlation · estimation",
        )
        fig.update_layout(height=max(360, 32 * len(col["corr"]) + 100))
        st.plotly_chart(fig, width="stretch")
    with second:
        st.metric("Condition number", f"{col['cond']:.1f}")
        st.dataframe(
            col["vif"].style.format({"VIF": "{:.2f}"}).background_gradient(
                subset=["VIF"], cmap="Reds", vmin=1, vmax=15
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(f"Warning thresholds: VIF > {COLLINEAR_VIF:.0f}; condition number > {COLLINEAR_COND:.0f}.")
    high_vif = vif[vif > COLLINEAR_VIF]
    if col["cond"] > COLLINEAR_COND or len(high_vif):
        st.warning(
            "Collinearity can destabilize raw betas; orthogonal betas depend on factor order."
        )

    st.markdown("#### Estimation residual checks")
    st.dataframe(
        E.residual_diagnostics(res),
        hide_index=True,
        width="stretch",
    )

    st.markdown("#### Rolling stability")
    ro = requested_rolling(spec, "stability_rolling")
    if ro is None:
        st.caption("Rolling fits use only prior-window data for each causal attribution.")
    elif ro["betas"].empty:
        st.info("There is not enough history for a complete rolling window.")
    else:
        picked = st.multiselect(
            "Betas to display",
            factors,
            default=[factor for factor in factors if factor != "MKT"][:6] or factors,
            key="rolling_factor_selection",
        )
        first, second = st.columns(2)
        with first:
            fig = px.line(
                ro["betas"][picked],
                title=f"Rolling {spec.window}-period betas",
            )
            fig.add_vrect(
                x0=spec.hold[0], x1=spec.hold[1],
                fillcolor="orange", opacity=0.1, line_width=0,
            )
            fig.add_hline(y=0, line_color="grey", line_width=0.5)
            fig.update_layout(height=380, yaxis_title="beta", xaxis_title=None)
            st.plotly_chart(fig, width="stretch")
        with second:
            fig = px.line(ro["r2"], title="Rolling in-window R²")
            fig.add_vrect(
                x0=spec.hold[0], x1=spec.hold[1],
                fillcolor="orange", opacity=0.1, line_width=0,
            )
            fig.update_layout(height=380, yaxis_title="R²", xaxis_title=None, yaxis_range=[0, 1])
            st.plotly_chart(fig, width="stretch")

        with st.expander("Monthly risk shares"):
            if not ro["risk"].empty:
                risk = ro["risk"].set_index("month")[factors + ["RESIDUAL"]]
                fig = px.area(risk, title="Rolling-window variance shares")
                fig.update_layout(height=340, yaxis_tickformat=".0%", yaxis_range=[0, 1])
                st.plotly_chart(fig, width="stretch")

    with st.expander("Notebook consistency check"):
        st.caption("Re-fit the default model against all cached notebook-04 targets.")
        if st.button("Run consistency check", key="run_consistency_check"):
            st.session_state["consistency_results"] = reproduction_check()
        check = st.session_state.get("consistency_results")
        if check is not None:
            if check["ok"].all():
                st.success(
                    f"All {len(check)} targets match (max relative difference "
                    f"{check['max_abs_diff'].max():.1e})."
                )
            else:
                st.error(f"{(~check['ok']).sum()} cached targets differ.")
            st.dataframe(check, hide_index=True, width="stretch")

# ---- Compare -------------------------------------------------------------------------------------------------
elif workspace == "Compare":
    st.caption("Compare named targets and factor sets using the same estimation and holdout windows.")
    scenario_names = ["A", "B", "C", "D"]
    st.session_state.setdefault("compare_scenario_count", 1)
    extra_count = st.session_state["compare_scenario_count"]
    controls = st.columns([1, 1, 4])
    with controls[0]:
        if st.button("Add scenario", disabled=extra_count >= 3, key="add_compare_scenario"):
            st.session_state["compare_scenario_count"] += 1
            st.rerun()
    with controls[1]:
        if st.button("Remove last", disabled=extra_count <= 1, key="remove_compare_scenario"):
            removed = scenario_names[extra_count]
            for key in (f"cmp_target_{removed}", f"cmp_name_{removed}"):
                st.session_state.pop(key, None)
            st.session_state["compare_scenario_count"] -= 1
            st.rerun()

    active_names = scenario_names[:extra_count + 1]
    target_options = TARGETS["target"].tolist()
    target_selections = {}
    scenario_labels = {}
    target_cols = st.columns(len(active_names), gap="medium")
    for index, (name, colx) in enumerate(zip(active_names, target_cols)):
        with colx:
            default_name = "Current setup" if name == "A" else ("Market baseline" if name == "B" else f"Scenario {name}")
            scenario_labels[name] = st.text_input(
                f"Name {name}",
                value=default_name,
                key=f"cmp_name_{name}",
            )
            default_target = (
                "ALL_core" if name == "B" and "ALL_core" in target_options else target
            )
            current_target = st.session_state.get(f"cmp_target_{name}", default_target)
            selected_target = st.selectbox(
                f"Target {name}",
                target_options,
                index=target_options.index(current_target) if current_target in target_options else 0,
                format_func=target_label,
                key=f"cmp_target_{name}",
                help="Open the list and type a ticker or company name to search.",
            )
            target_selections[name] = selected_target

    with st.expander("Understand the selected comparison targets"):
        selected_target_info = TARGETS[TARGETS["target"].isin(target_selections.values())]
        st.dataframe(
            selected_target_info[["target", "name", "group", "basket_type", "description"]]
            .drop_duplicates("target"),
            hide_index=True,
            width="stretch",
        )

    selection_key = "compare_factor_selection"
    if selection_key not in st.session_state:
        initial = FT[["name", "ai_tier", "bucket", "story"]].rename(columns={"name": "factor"})
        initial["available"] = initial["factor"].isin(
            set(FT.loc[FT["available_neutral" if neutral else "available_raw"], "name"])
        )
        initial["A"] = initial["factor"].isin(factors)
        initial["B"] = initial["factor"].isin(E.lm.MODELS[E.lm.BASELINE_MODEL])
        st.session_state[selection_key] = initial

    table = st.session_state[selection_key].copy()
    for name in active_names:
        if name not in table:
            defaults = E.lm.MODELS[E.lm.BASELINE_MODEL] if name == "B" else factors
            table[name] = table["factor"].isin(defaults)
    available_column = "available_neutral" if neutral else "available_raw"
    table["available"] = table["factor"].isin(set(FT.loc[FT[available_column], "name"]))
    table = table.sort_values(["bucket", "factor"], kind="stable")
    with st.expander("Edit scenario factor selections", expanded=False):
        edited = st.data_editor(
            table[["factor", "ai_tier", "bucket", "available", *active_names]],
            key=f"compare_factor_editor_{len(active_names)}",
            hide_index=True,
            width="stretch",
            height=min(34 * (len(table) + 1), 420),
            disabled=["factor", "ai_tier", "bucket", "available"],
            column_config={
                "factor": st.column_config.TextColumn("Factor", width="small"),
                "ai_tier": st.column_config.TextColumn("Tier", width="small"),
                "bucket": st.column_config.TextColumn("Bucket"),
                "available": st.column_config.CheckboxColumn("In data", width="small"),
                **{
                    name: st.column_config.CheckboxColumn(f"Use in {name}", width="small")
                    for name in active_names
                },
            },
        )
        updated = table.set_index("factor").copy()
        edited_indexed = edited.set_index("factor")
        for name in active_names:
            updated[name] = edited_indexed[name]
        updated["available"] = edited_indexed["available"]
        st.session_state[selection_key] = updated.reset_index()
        with st.popover("Explain factors"):
            st.dataframe(
                table[["factor", "bucket", "story"]].rename(
                    columns={"factor": "Factor", "bucket": "Bucket", "story": "What it measures"}
                ),
                hide_index=True,
                width="stretch",
            )

    selections = st.session_state[selection_key].set_index("factor")
    scenarios = []
    for name in active_names:
        selected = selections.index[
            selections[name].fillna(False).astype(bool)
            & selections["available"].astype(bool)
        ].tolist()
        if "MKT" in FT["name"].values and "MKT" not in selected:
            selected.insert(0, "MKT")
        elif "MKT" in selected:
            selected = ["MKT"] + [factor for factor in selected if factor != "MKT"]
        scenarios.append((
            scenario_labels[name].strip(),
            replace(spec, target=target_selections[name], factors=tuple(selected)),
        ))

    signature = tuple(scenarios)
    blank_names = any(not name.strip() for name, _ in signature)
    duplicate_names = len({name for name, _ in signature}) != len(signature)
    if blank_names:
        st.error("Give every scenario a name.")
    if duplicate_names:
        st.error("Scenario names must be unique.")
    if st.button(
        "Run comparison",
        type="primary",
        key="run_scenario_comparison",
        disabled=blank_names or duplicate_names,
    ):
        with st.spinner("Fitting scenarios …"):
            st.session_state["comparison_result"] = {
                "signature": signature,
                "table": compare_results(signature),
            }
    saved = st.session_state.get("comparison_result")
    if saved is None:
        st.info("Configure the scenarios, then run the comparison.")
    elif saved["signature"] != signature:
        st.info("Scenario settings changed. Run the comparison again to refresh the results.")
    else:
        comparison = saved["table"]
        st.dataframe(
            comparison,
            hide_index=True,
            width="stretch",
            column_config={
                "r2_est": st.column_config.NumberColumn("R² · estimation", format="%.3f"),
                "adj_r2_est": st.column_config.NumberColumn("Adjusted R²", format="%.3f"),
                "r2_oos_hold": st.column_config.NumberColumn("R² · holdout OOS", format="%.3f"),
                "delta_oos_vs_first": st.column_config.NumberColumn("Δ OOS vs A", format="%+.3f"),
                "r2_hold_refit": st.column_config.NumberColumn("R² · holdout refit", format="%.3f"),
                "resid_vol_ann": st.column_config.NumberColumn("Residual vol", format="%.1%"),
                "alpha_ann": st.column_config.NumberColumn("Annual alpha", format="%.1%"),
            },
        )
        with st.expander("Factor orders used"):
            st.dataframe(comparison[["scenario", "factors"]], hide_index=True, width="stretch")

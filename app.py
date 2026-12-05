import html
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from dss_logic import (
    FORMATIONS,
    TransferTerms,
    annual_amortisation,
    best_xi,
    infer_formation,
    purchase_fees,
    sale_fees,
    seasons_left,
    transfer_summary,
    xi_summary,
)
from preprocess import EPLDataPreprocessor
from train import FairWageTrainer


BASE_DIR = Path(__file__).resolve().parent
RAW_PATH = BASE_DIR / "epl_players_fc24.csv"
PREPROCESSED_PATH = BASE_DIR / "epl_players_preprocessed.csv"
DATA_PATH = BASE_DIR / "epl_players_scored.csv"
WEIGHTS_PATH = BASE_DIR / "model_weights.json"


st.set_page_config(
    page_title="EPL Wage & Transfer DSS",
    page_icon="⚽",
    layout="wide",
)

CUSTOM_CSS = """
<style>
  html, body, .stApp, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
  .stApp p, .stApp label, .stApp input, .stApp button, .stApp textarea,
  [data-testid="stSidebar"], [data-testid="stMarkdownContainer"],
  [data-testid="stTabs"] button, .dss-card, .dss-badge {
    font-family: "Times New Roman", Times, serif !important;
  }
  .dss-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 8px;
    margin-bottom: 8px;
  }
  @media (max-width: 900px) {
    .dss-grid {
      grid-template-columns: 1fr;
    }
  }
  .dss-card {
    background: var(--secondary-background-color);
    border: 1px solid rgba(128, 128, 128, 0.35);
    border-radius: 0;
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 88px;
    box-sizing: border-box;
  }
  .dss-card--ok { border-left: 3px solid #22c55e; }
  .dss-card--warn { border-left: 3px solid #f59e0b; }
  .dss-card--danger { border-left: 3px solid #ef4444; }
  .dss-card--info { border-left: 3px solid #3b82f6; }
  .dss-card--neutral { border-left: 3px solid rgba(128, 128, 128, 0.55); }

  .dss-label {
    font-size: 0.74rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    opacity: 0.72;
    margin-bottom: 4px;
  }
  .dss-value {
    font-size: 1.35rem;
    font-weight: 700;
    line-height: 1.15;
    font-variant-numeric: tabular-nums;
    margin-bottom: 4px;
  }
  .dss-sub {
    font-size: 0.80rem;
    opacity: 0.82;
    line-height: 1.3;
    font-variant-numeric: tabular-nums;
  }
  .dss-badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 0;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    color: #ffffff;
    width: fit-content;
    margin-bottom: 4px;
  }
  .dss-badge--ok { background: #16a34a; }
  .dss-badge--warn { background: #d97706; }
  .dss-badge--danger { background: #dc2626; }
  .dss-badge--info { background: #2563eb; }
  .dss-pos { color: #22c55e; font-weight: 600; }
  .dss-neg { color: #ef4444; font-weight: 600; }
  .dss-muted { opacity: 0.75; }

  /* Sharp corners for Streamlit bordered containers too */
  [data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 0 !important;
  }
</style>
"""


def eur_m(x: float) -> str:
    """Format euros in millions, e.g. €12.5m or −€9.0m."""
    sign = "−" if x < 0 else ""
    return f"{sign}€{abs(x) / 1e6:,.1f}m"


MONEY_COLS = [
    "wage_eur", "fair_wage_eur", "wage_diff_eur", "value_eur", "transfer_fee_eur", "fee_eur",
    "amortisation_per_year_eur", "annual_cost_eur",
]


def money_config(df: pd.DataFrame) -> dict:
    """Thousands separators for every euro column that is present."""
    return {c: st.column_config.NumberColumn(c, format="localized") for c in MONEY_COLS if c in df.columns}


def render_card(label: str, value_html: str, sub_html: str, tone: str = "neutral") -> str:
    return (
        f'<div class="dss-card dss-card--{tone}">'
        f'  <div class="dss-label">{html.escape(label)}</div>'
        f'  <div>{value_html}</div>'
        f'  <div class="dss-sub">{sub_html}</div>'
        f'</div>'
    )


def ensure_artifacts() -> None:
    """Rebuild the scored dataset and model weights when they are missing or stale.

    The generated CSVs are not committed, so a fresh clone would otherwise crash.
    Rebuilding from the raw file also keeps model_weights.json in sync with the data.
    """
    outputs = [DATA_PATH, WEIGHTS_PATH]
    inputs = [RAW_PATH, BASE_DIR / "preprocess.py", BASE_DIR / "train.py"]
    missing = any(not p.exists() for p in outputs)
    if not missing:
        # An older scored file without the finance / line-up columns must be rebuilt too.
        header = pd.read_csv(DATA_PATH, nrows=0).columns
        missing = not {"value_eur", "contract_end", "club_position"}.issubset(header)
    stale = not missing and max(p.stat().st_mtime for p in inputs) > min(p.stat().st_mtime for p in outputs)
    if missing or stale:
        with st.spinner("Building data and model (preprocess -> train)..."):
            EPLDataPreprocessor(str(RAW_PATH), str(PREPROCESSED_PATH)).run()
            FairWageTrainer(
                input_path=str(PREPROCESSED_PATH),
                scored_output_path=str(DATA_PATH),
                weights_output_path=str(WEIGHTS_PATH),
            ).run()
        st.cache_data.clear()


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    # short_name is NOT unique (e.g. two "B. Johnson", two "A. Onana"), so every
    # selection in the UI is keyed by player_id and shown with the club name.
    df["player_label"] = df["short_name"] + " (" + df["club_name"] + ")"
    return df


@st.cache_data
def load_model_info() -> dict:
    with open(WEIGHTS_PATH, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def predict_fair_wage(model_info: dict, rows: pd.DataFrame) -> np.ndarray:
    """Re-apply the stored Ridge model (model base) to new inputs: fair wage in EUR/week."""
    feats = model_info["features"]
    x = (rows[feats].to_numpy(dtype=float) - np.array(model_info["scaler_mean"])) / np.array(model_info["scaler_scale"])
    return np.exp(model_info["intercept"] + x @ np.array(model_info["coefficients"]))


def apply_rules(df: pd.DataFrame, overpaid_ratio: float, underpaid_ratio: float) -> pd.DataFrame:
    out = df.copy()
    out["wage_diff_eur"] = out["wage_eur"] - out["fair_wage_eur"]
    out["wage_ratio"] = (out["wage_eur"] / out["fair_wage_eur"]).round(3)

    def _label(r: float) -> str:
        if r >= overpaid_ratio:
            return "Overpaid"
        if r <= underpaid_ratio:
            return "Underpaid"
        return "Fair"

    out["wage_status"] = out["wage_ratio"].apply(_label)
    return out


def render_fixed_scatter(squad_df: pd.DataFrame, show_source: bool = False) -> None:
    if squad_df.empty:
        st.info("No players in squad to display.")
        return

    max_val = float(max(squad_df["wage_eur"].max(), squad_df["fair_wage_eur"].max(), 10000))
    axis_max = max_val * 1.08
    diag_df = pd.DataFrame({"x": [0, axis_max], "y": [0, axis_max]})

    diag_line = (
        alt.Chart(diag_df)
        .mark_line(strokeDash=[5, 5], color="gray")
        .encode(
            x=alt.X("x:Q", scale=alt.Scale(domain=[0, axis_max])),
            y=alt.Y("y:Q", scale=alt.Scale(domain=[0, axis_max])),
        )
    )

    tooltips = [
        "short_name", "primary_pos", "age", "overall", "potential",
        alt.Tooltip("wage_eur:Q", format=",.0f", title="Actual (€)"),
        alt.Tooltip("fair_wage_eur:Q", format=",.0f", title="ML Fair (€)"),
        alt.Tooltip("wage_diff_eur:Q", format="+,.0f", title="Diff (€)"),
        "wage_status",
    ]
    if show_source and "source" in squad_df.columns:
        tooltips.append("source")

    points = (
        alt.Chart(squad_df)
        .mark_circle(size=90)
        .encode(
            x=alt.X("fair_wage_eur:Q", title="ML Fair Wage (€/week)", scale=alt.Scale(domain=[0, axis_max])),
            y=alt.Y("wage_eur:Q", title="Actual Wage (€/week)", scale=alt.Scale(domain=[0, axis_max])),
            color=alt.Color(
                "wage_status:N",
                scale=alt.Scale(
                    domain=["Overpaid", "Fair", "Underpaid"],
                    range=["#e74c3c", "#95a5a6", "#22c55e"],
                ),
                title="Status",
            ),
            tooltip=tooltips,
        )
    )
    chart = (diag_line + points).properties(height=420).configure(font="Times New Roman")
    st.altair_chart(chart, width="stretch")


def evaluate_budget_status(
    wage_bill: int,
    wage_cap: int,
    warn_cap_pct: int,
    overpaid_df: pd.DataFrame,
    has_changes: bool = False,
    xi_delta: float = 0.0,
    net_spend: float = 0.0,
    transfer_budget: float | None = None,
) -> tuple[str, str, str]:
    """Rule-based choice step: wage cap, transfer budget, then starting-XI quality."""
    cap_pct = (wage_bill / wage_cap) * 100 if wage_cap > 0 else 0.0
    headroom = wage_cap - wage_bill

    if cap_pct > 100:
        if not overpaid_df.empty:
            top = overpaid_df.iloc[0]
            sub = (
                f"Suggested cut: <b>{html.escape(str(top['short_name']))}</b> "
                f"(€{top['wage_eur']:,.0f} vs fair €{top['fair_wage_eur']:,.0f})."
            )
        else:
            sub = "Reduce wages or raise the club budget cap."
        return "danger", "OVER BUDGET", sub

    if transfer_budget is not None and net_spend > transfer_budget:
        return (
            "danger",
            "OVER TRANSFER BUDGET",
            f"Net transfer spend {eur_m(net_spend)} exceeds the {eur_m(transfer_budget)} budget. Sell first or pick cheaper targets.",
        )

    if has_changes and xi_delta < 0:
        return (
            "warn",
            "WEAKER XI",
            f"Starting XI rating {xi_delta:+.2f} OVR. Affordable, but the first team gets weaker.",
        )

    if has_changes and cap_pct <= warn_cap_pct:
        return (
            "ok",
            "RECOMMENDED",
            f"Under cap ({cap_pct:.1f}%), starting XI {xi_delta:+.2f} OVR, net spend {eur_m(net_spend)}. Ready to approve.",
        )

    if cap_pct >= warn_cap_pct:
        return (
            "warn",
            "NEAR CAP",
            f"Only €{headroom:,.0f}/wk remaining. Review {len(overpaid_df)} overpaid players.",
        )

    return (
        "info",
        "HEALTHY",
        f"Safe margin ({cap_pct:.1f}% used). €{headroom:,.0f}/wk available for transfers.",
    )


def render_xi_table(xi: pd.DataFrame, extra_cols: list[str] | None = None) -> None:
    cols = ["xi_line", "short_name", "primary_pos", "age", "overall", "wage_eur", "value_eur", "contract_end"]
    cols += [c for c in (extra_cols or []) if c in xi.columns]
    show = xi.copy()
    show["xi_line"] = np.where(show["out_of_position"], show["xi_line"] + " (out of position)", show["xi_line"])
    order = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}
    show["_o"] = xi["xi_line"].map(order).fillna(4)
    table = show.sort_values(["_o", "overall"], ascending=[True, False])[cols].rename(columns={"xi_line": "line"})
    st.dataframe(
        table,
        width="stretch",
        hide_index=True,
        height=(len(table) + 1) * 35 + 3,  # show all 11 starters without scrolling
        column_config=money_config(table),
    )


def render_sensitivity_tab(
    selected_club: str,
    base_squad: pd.DataFrame,
    market_pool: pd.DataFrame,
    model_info: dict,
    base_wage: int,
    wage_cap: int,
    warn_cap_pct: int,
    overpaid_ratio: float,
    underpaid_ratio: float,
    formation: str,
    terms: TransferTerms,
    transfer_budget: float,
) -> None:
    """Sensitivity analysis and goal seeking (Laudon Ch. 12, DSS analysis types)."""
    st.subheader(f"{selected_club} — Sensitivity Analysis & Goal Seeking")
    st.caption(
        "What-if asks *what happens if we change X*. Sensitivity analysis asks *how much do the results move "
        "when an input changes*. Goal seeking works backwards: *what input do we need to hit a target*."
    )

    # ---------- A. Sensitivity analysis ----------
    st.markdown("#### A. Sensitivity analysis")
    s1, s2 = st.columns(2)

    with s1:
        adj = np.arange(-20, 21, 1)
        sens_wage = pd.DataFrame({
            "Wage adjustment (%)": adj,
            "Budget used (%)": base_wage * (1 + adj / 100.0) / wage_cap * 100 if wage_cap > 0 else 0.0,
        })
        ref = pd.DataFrame({"y": [100, warn_cap_pct], "Line": ["Budget cap (100%)", f"Warning ({warn_cap_pct}%)"]})
        line = alt.Chart(sens_wage).mark_line().encode(
            x="Wage adjustment (%):Q", y=alt.Y("Budget used (%):Q", scale=alt.Scale(zero=False)),
            tooltip=["Wage adjustment (%)", alt.Tooltip("Budget used (%):Q", format=".1f")],
        )
        rules = alt.Chart(ref).mark_rule(strokeDash=[5, 5]).encode(
            y=alt.Y("y:Q", title="Budget used (%)"), color=alt.Color("Line:N", scale=alt.Scale(range=["#ef4444", "#f59e0b"]), title=None),
        )
        st.markdown("**Budget usage vs. squad-wide wage change**")
        st.altair_chart((line + rules).properties(height=300).configure(font="Times New Roman"), width="stretch")

    with s2:
        thresholds = np.round(np.arange(1.05, 1.61, 0.05), 2)
        ratios = base_squad["wage_eur"] / base_squad["fair_wage_eur"]
        sens_thr = pd.DataFrame({
            "Overpaid threshold (x fair wage)": thresholds,
            "Overpaid players": [int((ratios >= t).sum()) for t in thresholds],
        })
        bars = alt.Chart(sens_thr).mark_bar().encode(
            x=alt.X("Overpaid threshold (x fair wage):O"),
            y="Overpaid players:Q",
            color=alt.condition(
                alt.datum["Overpaid threshold (x fair wage)"] == round(overpaid_ratio, 2),
                alt.value("#ef4444"), alt.value("#95a5a6"),
            ),
            tooltip=["Overpaid threshold (x fair wage)", "Overpaid players"],
        )
        st.markdown("**How many players are 'Overpaid' under each threshold**")
        st.altair_chart(bars.properties(height=300).configure(font="Times New Roman"), width="stretch")
        st.caption(f"Red bar = current threshold ({overpaid_ratio:.2f}x). A steep curve means the list depends heavily on the rule chosen.")

    st.markdown("**Starting XI rating under each formation**")
    form_df = pd.DataFrame([
        {"Formation": f, "Starting XI rating": round(xi_summary(base_squad, f).rating, 2)} for f in FORMATIONS
    ])
    lo, hi = form_df["Starting XI rating"].min(), form_df["Starting XI rating"].max()
    form_bars = alt.Chart(form_df).mark_bar(clip=True).encode(
        x=alt.X("Formation:N", sort=list(FORMATIONS)),
        y=alt.Y("Starting XI rating:Q", scale=alt.Scale(domain=[float(np.floor(lo - 1)), float(np.ceil(hi + 0.5))])),
        color=alt.condition(alt.datum["Formation"] == formation, alt.value("#2563eb"), alt.value("#95a5a6")),
        tooltip=["Formation", "Starting XI rating"],
    )
    st.altair_chart(form_bars.properties(height=240).configure(font="Times New Roman"), width="stretch")
    best_form = form_df.loc[form_df["Starting XI rating"].idxmax()]
    st.caption(
        f"Blue = formation selected in the sidebar ({formation}). The squad's strongest shape is "
        f"{best_form['Formation']} ({best_form['Starting XI rating']:.2f}); a flat profile means squad depth is balanced across lines."
    )

    st.markdown("**Fair wage sensitivity to a player's rating**")
    labels = dict(zip(base_squad["player_id"], base_squad["short_name"] + " · OVR " + base_squad["overall"].astype(str)))
    pid = st.selectbox(
        "Player",
        base_squad.sort_values("wage_eur", ascending=False)["player_id"].tolist(),
        format_func=lambda x: labels.get(x, str(x)),
        key="sens_player",
    )
    player = base_squad[base_squad["player_id"] == pid].iloc[0]
    deltas = np.arange(-5, 6, 1)
    grid = pd.DataFrame([player] * len(deltas)).reset_index(drop=True)
    grid["overall"] = player["overall"] + deltas
    grid["potential"] = np.maximum(player["potential"], grid["overall"])
    grid["fair_wage_eur"] = predict_fair_wage(model_info, grid)
    sens_ovr = pd.DataFrame({
        "OVR": grid["overall"],
        "Model fair wage (€/wk)": grid["fair_wage_eur"].round(),
    })
    fair_line = alt.Chart(sens_ovr).mark_line(point=True).encode(
        x=alt.X("OVR:O"), y=alt.Y("Model fair wage (€/wk):Q"),
        tooltip=["OVR", alt.Tooltip("Model fair wage (€/wk):Q", format=",.0f")],
    )
    actual_rule = alt.Chart(pd.DataFrame({"y": [player["wage_eur"]]})).mark_rule(color="#ef4444", strokeDash=[4, 4]).encode(
        y=alt.Y("y:Q", title="Model fair wage (€/wk)")
    )
    st.altair_chart((fair_line + actual_rule).properties(height=260).configure(font="Times New Roman"), width="stretch")
    breakeven = sens_ovr[sens_ovr["Model fair wage (€/wk)"] >= player["wage_eur"]]
    if player["wage_eur"] <= player["fair_wage_eur"]:
        st.caption(f"Red dashed line = actual wage €{player['wage_eur']:,.0f}/wk. The wage is already justified at the current rating.")
    elif not breakeven.empty:
        st.caption(
            f"Red dashed line = actual wage €{player['wage_eur']:,.0f}/wk. "
            f"The wage would be justified from OVR {int(breakeven['OVR'].iloc[0])} upwards."
        )
    else:
        st.caption(f"Red dashed line = actual wage €{player['wage_eur']:,.0f}/wk. Even +5 OVR would not justify this wage.")

    # ---------- B. Goal seeking ----------
    st.markdown("#### B. Goal seeking")
    target_pct = st.slider("Target budget usage (%)", 70, 100, max(70, warn_cap_pct - 5), 1, key="goal_target")
    target_bill = wage_cap * target_pct / 100.0
    gap = base_wage - target_bill

    g1, g2 = st.columns(2)
    with g1:
        needed_adj = (target_bill / base_wage - 1) * 100 if base_wage > 0 else 0.0
        tone = "ok" if gap <= 0 else ("warn" if needed_adj >= -10 else "danger")
        sub = (
            f"Target bill €{target_bill:,.0f}/wk vs current €{base_wage:,.0f}/wk."
            if gap > 0 else f"Already at target: €{-gap:,.0f}/wk free for new signings."
        )
        st.markdown(
            render_card("Option 1: squad-wide wage change needed", f'<div class="dss-value">{needed_adj:+.1f}%</div>', sub, tone=tone),
            unsafe_allow_html=True,
        )
    with g2:
        overpaid = base_squad[base_squad["wage_eur"] / base_squad["fair_wage_eur"] >= overpaid_ratio]
        overpaid = overpaid.sort_values("wage_diff_eur", ascending=False)
        signing_budget, budget_note = max(0.0, -gap), f"at {target_pct}% budget usage"
        if gap > 0:
            cum = overpaid["wage_eur"].cumsum()
            n_needed = int((cum < gap).sum()) + 1
            if not overpaid.empty and cum.iloc[-1] >= gap:
                release = overpaid.head(n_needed)
                after_xi = xi_summary(base_squad[~base_squad["player_id"].isin(release["player_id"])], formation)
                base_xi_rating = xi_summary(base_squad, formation).rating
                release_income = float(sale_fees(release, terms).sum())
                signing_budget = float(release["wage_eur"].sum() - gap)
                budget_note = f"after Option 2 releases, at {target_pct}% budget usage"
                st.markdown(
                    render_card(
                        "Option 2: release most overpaid players",
                        f'<div class="dss-value">{len(release)} player(s)</div>',
                        "Saves €{:,.0f}/wk: {}<br>Sale income ≈ <b>{}</b> &nbsp;|&nbsp; Starting XI {:+.2f} OVR".format(
                            release["wage_eur"].sum(), html.escape(", ".join(release["short_name"])),
                            eur_m(release_income), after_xi.rating - base_xi_rating,
                        ),
                        tone="warn" if after_xi.rating >= base_xi_rating else "danger",
                    ),
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    render_card(
                        "Option 2: release most overpaid players",
                        '<div class="dss-value">Not enough</div>',
                        f"Releasing all {len(overpaid)} overpaid players saves €{overpaid['wage_eur'].sum():,.0f}/wk, below the €{gap:,.0f}/wk gap.",
                        tone="danger",
                    ),
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                render_card("Option 2: release most overpaid players", '<div class="dss-value">Not needed</div>',
                            "The squad already meets the target.", tone="ok"),
                unsafe_allow_html=True,
            )

    st.write("")
    st.markdown("**Signings that would start and fit both budgets**")
    headroom_at_target = signing_budget
    pos = st.selectbox("Position line", ["ALL", "GK", "DEF", "MID", "FWD"], key="goal_pos")
    pool = market_pool if pos == "ALL" else market_pool[market_pool["pos_group"] == pos]
    pool = pool.assign(
        transfer_fee_eur=purchase_fees(pool, terms),
        wage_ratio=(pool["wage_eur"] / pool["fair_wage_eur"]).round(3),
    )
    pool = pool[(pool["wage_eur"] <= headroom_at_target) & (pool["transfer_fee_eur"] <= transfer_budget)]
    if headroom_at_target <= 0:
        st.info(f"No wage room {budget_note}. Use Option 1, or raise the target.")
        return
    base_xi_rating = xi_summary(base_squad, formation).rating
    # A newcomer can only change the XI if he beats the weakest starter in his line
    # (or the line is short), so skip everyone else before the exact recomputation.
    base_xi_df = best_xi(base_squad, formation)
    weakest = base_xi_df[~base_xi_df["out_of_position"]].groupby("xi_line")["overall"].min()
    full_lines = {g for g, n in FORMATIONS[formation].items()
                  if (base_xi_df["xi_line"].eq(g) & ~base_xi_df["out_of_position"]).sum() == n}
    can_start = pool.apply(
        lambda r: r["pos_group"] not in full_lines or r["overall"] > weakest.get(r["pos_group"], 0), axis=1
    ) if len(pool) else pd.Series(dtype=bool)
    pool = pool[can_start] if len(pool) else pool
    if len(base_xi_df) == 11 and not base_xi_df["out_of_position"].any():
        # Full XI, everyone in position: the newcomer replaces the weakest starter in his line.
        gains = ((pool["overall"] - pool["pos_group"].map(weakest)) / 11).tolist()
    else:
        gains = []
        for _, cand in pool.iterrows():
            trial = pd.concat([base_squad, cand.to_frame().T], ignore_index=True)
            trial["overall"] = trial["overall"].astype(int)
            trial["potential"] = trial["potential"].astype(int)
            gains.append(xi_summary(trial, formation).rating - base_xi_rating)
    pool = pool.assign(xi_gain=np.round(gains, 2) if gains else [])
    candidates = pool[pool["xi_gain"] > 0].copy()
    if candidates.empty:
        st.info(
            f"No player from another club would enter the {formation} starting XI within €{headroom_at_target:,.0f}/wk "
            f"in wages and a {eur_m(transfer_budget)} fee."
        )
        return
    candidates["amortisation_per_year_eur"] = annual_amortisation(candidates["transfer_fee_eur"], terms)
    candidates["annual_cost_eur"] = candidates["wage_eur"] * 52 + candidates["amortisation_per_year_eur"]
    candidates["xi_gain_per_€m_cost"] = (candidates["xi_gain"] / (candidates["annual_cost_eur"] / 1e6)).round(3)
    candidates["wage_status"] = np.where(
        candidates["wage_ratio"] <= underpaid_ratio, "Underpaid",
        np.where(candidates["wage_ratio"] >= overpaid_ratio, "Overpaid", "Fair"),
    )
    st.caption(
        f"Wage budget {budget_note}: €{headroom_at_target:,.0f}/wk; fee ≤ transfer budget {eur_m(transfer_budget)}. "
        f"xi_gain = change in the {formation} starting XI rating if the player joins. "
        f"annual_cost = wages × 52 + fee / {terms.contract_years} yrs. Sorted by XI gain per €1m of annual cost."
    )
    st.dataframe(
        candidates.sort_values(["xi_gain_per_€m_cost", "xi_gain"], ascending=False).head(15)[
            ["short_name", "club_name", "primary_pos", "age", "overall", "xi_gain",
             "wage_eur", "transfer_fee_eur", "amortisation_per_year_eur", "annual_cost_eur",
             "xi_gain_per_€m_cost", "wage_status", "contract_end"]
        ],
        width="stretch",
        hide_index=True,
        column_config=money_config(candidates),
    )


def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    ensure_artifacts()
    df = load_data()
    model_info = load_model_info()

    st.title("EPL Football Wage & Transfer DSS")
    st.caption("Decision Support System: Base Club Financial Audit + What-If Simulator + Sensitivity & Goal Seeking + ML Fair Wage")

    # ---------------- SIDEBAR: CLUB & GLOBAL RULES ----------------
    st.sidebar.header("Club & Budget Settings")
    st.sidebar.caption("Default budget = 105% of the current wage bill (assumption: real club budgets are not public).")
    clubs = sorted(df["club_name"].unique().tolist())
    default_idx = clubs.index("Manchester United") if "Manchester United" in clubs else 0
    selected_club = st.sidebar.selectbox("Select Club", clubs, index=default_idx)

    base_raw = df[df["club_name"] == selected_club].copy()
    market_pool = df[df["club_name"] != selected_club].copy()

    base_wage = int(base_raw["wage_eur"].sum())
    default_cap = int(round(base_wage * 1.05 / 50000) * 50000)
    min_cap = max(200000, int(round(base_wage * 0.6 / 50000) * 50000))
    max_cap = int(round(base_wage * 1.4 / 50000) * 50000)

    wage_cap = st.sidebar.slider(
        "Club's Weekly Wage Budget (€)",
        min_value=min_cap,
        max_value=max_cap,
        value=default_cap,
        step=50000,
        format="€%d",
    )

    with st.sidebar.expander("Decision Rules Thresholds"):
        overpaid_ratio = st.slider("Overpaid threshold (Actual / Fair ≥)", 1.10, 1.50, 1.25, 0.05)
        underpaid_ratio = st.slider("Underpaid threshold (Actual / Fair ≤)", 0.50, 0.90, 0.80, 0.05)
        warn_cap_pct = st.slider("Near-cap warning (% of budget)", 80, 98, 90, 1)

    base_formation = infer_formation(base_raw)
    formation_names = list(FORMATIONS)
    formation = st.sidebar.selectbox(
        "Formation for the starting XI",
        formation_names,
        index=formation_names.index(base_formation),
        help="Defaults to the club's FC 24 line-up shape. Squad quality = rating of the best XI in this formation.",
    )

    with st.sidebar.expander("Transfer Market & Amortisation"):
        transfer_budget = st.slider("Transfer budget, net spend (€m)", 0, 400, 100, 5) * 1e6
        buy_premium = st.slider("Fee paid above market value (%)", 0, 50, 0, 5)
        sell_pct = st.slider("Sale price (% of market value)", 50, 120, 100, 5)
        expiring_discount = st.slider("Extra discount, ≤1 season left on contract (%)", 0, 60, 30, 5)
        contract_years = st.slider("Contract length of new signings (years)", 1, 5, 5, 1)
        st.caption(
            "Fees are based on FC 24 market value and amortised straight-line over the contract: "
            "annual cost = fee / contract years. New signings keep their current wage."
        )
    terms = TransferTerms(
        buy_premium_pct=buy_premium,
        sell_pct=sell_pct,
        expiring_discount_pct=expiring_discount,
        contract_years=contract_years,
    )

    # ---------------- BASELINE CALCULATIONS (UNMODIFIED) ----------------
    base_squad = apply_rules(base_raw, overpaid_ratio, underpaid_ratio)
    base_cap_pct = (base_wage / wage_cap) * 100 if wage_cap > 0 else 0.0
    base_headroom = wage_cap - base_wage
    base_over_amount = base_wage - wage_cap
    base_ovr = float(base_squad["overall"].mean())
    base_xi_df = best_xi(base_squad, formation)
    base_xi = xi_summary(base_squad, formation)
    base_age = float(base_squad["age"].mean())
    base_overpaid = base_squad[base_squad["wage_status"] == "Overpaid"].sort_values("wage_diff_eur", ascending=False)
    base_overpay_eur = int(base_overpaid["wage_diff_eur"].sum()) if not base_overpaid.empty else 0

    base_tone, base_status_label, base_status_sub = evaluate_budget_status(
        base_wage, wage_cap, warn_cap_pct, base_overpaid
    )

    # ---------------- MAIN TABS ----------------
    tab_base, tab_whatif, tab_sens, tab_ml = st.tabs([
        "1. Base Club Overview",
        "2. What-If Simulator",
        "3. Sensitivity & Goal Seeking",
        "4. ML Model Metrics",
    ])

    # ==================== TAB 1: BASE CLUB OVERVIEW ====================
    with tab_base:
        st.subheader(f"{selected_club} — Base Financial & Squad Overview")

        # Row 1: Wage Paid | Wage Usage | Remaining / Over Budget
        usage_tone = "danger" if base_cap_pct > 100 else ("warn" if base_cap_pct >= warn_cap_pct else "ok")
        b_paid = render_card(
            "Wage Paid per Week (EUR)",
            f'<div class="dss-value">€{base_wage:,.0f} / wk</div>',
            f"Club budget cap: <b>€{wage_cap:,.0f}/wk</b> &nbsp;|&nbsp; Squad: <b>{len(base_squad)} players</b>",
            tone="neutral",
        )
        b_usage = render_card(
            "Wage Usage per Week",
            f'<div class="dss-value">{base_cap_pct:.1f}%</div>',
            f"€{base_wage:,.0f} of €{wage_cap:,.0f} weekly cap",
            tone=usage_tone,
        )
        if base_over_amount > 0:
            b_rem = render_card(
                "Over Budget",
                f'<div class="dss-value dss-neg">+€{base_over_amount:,.0f} / wk</div>',
                f"Exceeds cap by <b>+{base_cap_pct - 100:.1f}%</b>",
                tone="danger",
            )
        else:
            b_rem = render_card(
                "Remaining Budget",
                f'<div class="dss-value dss-pos">€{base_headroom:,.0f} / wk</div>',
                f"<b>{100 - base_cap_pct:.1f}%</b> budget headroom available",
                tone="warn" if base_cap_pct >= warn_cap_pct else "ok",
            )
        st.markdown(f'<div class="dss-grid">{b_paid}{b_usage}{b_rem}</div>', unsafe_allow_html=True)

        # Row 2: Avg Rating | Overpaid Players | Base Status
        b_ovr = render_card(
            f"Starting XI Rating ({formation})",
            f'<div class="dss-value">{base_xi.rating:.2f}</div>',
            f"Whole-squad avg: <b>{base_ovr:.2f}</b> &nbsp;|&nbsp; XI avg age: <b>{base_xi_df['age'].mean():.1f} yrs</b>",
            tone="info",
        )
        b_overpaid = render_card(
            "Overpaid Players (ML)",
            f'<div class="dss-value">{len(base_overpaid)} / {len(base_squad)} players</div>',
            f"Est. weekly overpay: <b>+€{base_overpay_eur:,.0f}/wk</b> (≥ {overpaid_ratio:.2f}× fair)",
            tone="danger" if len(base_overpaid) >= 8 else ("warn" if len(base_overpaid) > 0 else "ok"),
        )
        b_status = render_card(
            "Base Status (Decision Engine)",
            f'<span class="dss-badge dss-badge--{base_tone}">{base_status_label}</span>',
            base_status_sub,
            tone=base_tone,
        )
        st.markdown(f'<div class="dss-grid">{b_ovr}{b_overpaid}{b_status}</div>', unsafe_allow_html=True)

        # Row 3: Squad value | Expiring contracts | Transfer budget
        expiring = base_squad[seasons_left(base_squad["contract_end"]) <= 1]
        b_value = render_card(
            "Squad Market Value",
            f'<div class="dss-value">{eur_m(base_squad["value_eur"].sum())}</div>',
            f"Starting XI: <b>{eur_m(base_xi_df['value_eur'].sum())}</b>",
            tone="neutral",
        )
        b_exp = render_card(
            "Contracts Ending 2024 (≤1 season left)",
            f'<div class="dss-value">{len(expiring)} players</div>',
            f"Value at risk: <b>{eur_m(expiring['value_eur'].sum())}</b> &nbsp;|&nbsp; "
            f"in XI: <b>{int(expiring['player_id'].isin(base_xi.names).sum())}</b>",
            tone="warn" if expiring["player_id"].isin(base_xi.names).any() else "neutral",
        )
        b_tb = render_card(
            "Transfer Budget (net spend)",
            f'<div class="dss-value">{eur_m(transfer_budget)}</div>',
            f"New signings amortised over <b>{contract_years} yrs</b>",
            tone="info",
        )
        st.markdown(f'<div class="dss-grid">{b_value}{b_exp}{b_tb}</div>', unsafe_allow_html=True)

        st.markdown(f"#### Best Starting XI ({formation})")
        render_xi_table(base_xi_df)

        st.markdown("#### Actual Wage vs. ML Fair Wage (Base Squad)")
        render_fixed_scatter(base_squad, show_source=False)

        base_cols = [
            "short_name", "primary_pos", "age", "overall", "potential",
            "wage_eur", "fair_wage_eur", "wage_diff_eur", "wage_ratio", "wage_status",
            "value_eur", "contract_end",
        ]
        st.dataframe(
            base_squad[base_cols].sort_values("wage_diff_eur", ascending=False),
            width="stretch",
            hide_index=True,
            column_config=money_config(base_squad[base_cols]),
        )

    # ==================== TAB 2: WHAT-IF SIMULATOR ====================
    with tab_whatif:
        st.subheader(f"{selected_club} — What-If Transfer & Wage Simulator")

        with st.container(border=True):
            wc1, wc2, wc3 = st.columns([1.3, 1.3, 1.0])
            with wc1:
                sell_filter = st.selectbox(
                    "Filter Squad to Sell",
                    ["ALL", "Overpaid Only", "GK", "DEF", "MID", "FWD"],
                )
                if sell_filter == "ALL":
                    filtered_sell = base_squad
                elif sell_filter == "Overpaid Only":
                    filtered_sell = base_squad[base_squad["wage_status"] == "Overpaid"]
                else:
                    filtered_sell = base_squad[base_squad["pos_group"] == sell_filter]
                # Keep already-selected players in the options so changing the filter does not wipe the selection.
                already_sold = [p for p in st.session_state.get("sell_ids", []) if p in set(base_squad["player_id"])]
                st.session_state["sell_ids"] = already_sold  # drop players of a previously selected club
                sell_options = filtered_sell.sort_values("wage_eur", ascending=False)["player_id"].tolist()
                sell_options += [p for p in already_sold if p not in sell_options]
                sell_prices = sale_fees(base_squad, terms)
                sell_labels = {
                    pid: f"{name} · sells for {eur_m(fee)}"
                    for pid, name, fee in zip(base_squad["player_id"], base_squad["short_name"], sell_prices)
                }
                sold_ids = st.multiselect(
                    "Sell Players (Remove from Squad)",
                    sell_options,
                    format_func=lambda pid: sell_labels.get(pid, str(pid)),
                    key="sell_ids",
                )
            with wc2:
                pos_filter = st.selectbox("Filter Transfer Market by Line", ["ALL", "GK", "DEF", "MID", "FWD"])
                filtered_market = market_pool if pos_filter == "ALL" else market_pool[market_pool["pos_group"] == pos_filter]
                already_bought = [p for p in st.session_state.get("buy_ids", []) if p in set(market_pool["player_id"])]
                st.session_state["buy_ids"] = already_bought
                buy_options = filtered_market.sort_values("overall", ascending=False)["player_id"].tolist()
                buy_options += [p for p in already_bought if p not in buy_options]
                market_fees = purchase_fees(market_pool, terms)
                buy_labels = {
                    r.player_id: f"{r.player_label} · OVR {r.overall} · €{r.wage_eur:,.0f}/wk · fee {eur_m(fee)}"
                    for r, fee in zip(market_pool.itertuples(), market_fees)
                }
                bought_ids = st.multiselect(
                    "Buy Players (Add to Squad)",
                    buy_options,
                    format_func=lambda pid: buy_labels.get(pid, str(pid)),
                    key="buy_ids",
                )
            with wc3:
                wage_adj_pct = st.slider("Squad Wage Adjustment (%)", min_value=-20, max_value=20, value=0, step=1)

        kept_squad = base_raw[~base_raw["player_id"].isin(sold_ids)].copy()
        kept_squad["source"] = "Current"

        bought_squad = market_pool[market_pool["player_id"].isin(bought_ids)].copy()
        bought_squad["source"] = "New Signing"

        sim_squad = pd.concat([kept_squad, bought_squad], ignore_index=True)
        if wage_adj_pct != 0:
            sim_squad["wage_eur"] = (sim_squad["wage_eur"] * (1 + wage_adj_pct / 100.0)).round().astype(int)
        sim_squad = apply_rules(sim_squad, overpaid_ratio, underpaid_ratio)

        new_wage = int(sim_squad["wage_eur"].sum())
        wage_delta = new_wage - base_wage
        new_cap_pct = (new_wage / wage_cap) * 100 if wage_cap > 0 else 0.0
        new_headroom = wage_cap - new_wage
        new_over_amount = new_wage - wage_cap

        new_ovr = float(sim_squad["overall"].mean()) if len(sim_squad) else 0.0
        sim_xi_df = best_xi(sim_squad, formation)
        sim_xi = xi_summary(sim_squad, formation)
        xi_delta = sim_xi.rating - base_xi.rating
        sold_squad = base_squad[base_squad["player_id"].isin(sold_ids)]
        sim_overpaid = sim_squad[sim_squad["wage_status"] == "Overpaid"].sort_values("wage_diff_eur", ascending=False)
        sim_overpay_eur = int(sim_overpaid["wage_diff_eur"].sum()) if not sim_overpaid.empty else 0
        overpaid_delta = len(sim_overpaid) - len(base_overpaid)

        has_changes = bool(sold_ids or bought_ids or wage_adj_pct != 0)
        fin = transfer_summary(sold_squad, bought_squad, terms, wage_change_per_week=new_wage - base_wage)
        sim_tone, sim_status_label, sim_status_sub = evaluate_budget_status(
            new_wage, wage_cap, warn_cap_pct, sim_overpaid, has_changes=has_changes,
            xi_delta=xi_delta, net_spend=fin.net_spend, transfer_budget=transfer_budget,
        )

        # Row 1: What-If Wage Usage / Current Wage | Over/Remaining | Status
        sim_usage_tone = "danger" if new_cap_pct > 100 else ("warn" if new_cap_pct >= warn_cap_pct else "ok")
        w_delta_cls = "dss-neg" if wage_delta > 0 else ("dss-pos" if wage_delta < 0 else "dss-muted")
        w_usage = render_card(
            "What-If Wage Usage / Paid",
            f'<div class="dss-value">{new_cap_pct:.1f}% &nbsp;·&nbsp; €{new_wage:,.0f}</div>',
            f'Base: €{base_wage:,.0f}/wk &nbsp;|&nbsp; Change: <span class="{w_delta_cls}">{wage_delta:+,.0f} €/wk</span>',
            tone=sim_usage_tone,
        )
        if new_over_amount > 0:
            w_over = render_card(
                "Over Budget",
                f'<div class="dss-value dss-neg">+€{new_over_amount:,.0f} / wk</div>',
                f"Exceeds cap by <b>+{new_cap_pct - 100:.1f}%</b> (needs €{new_over_amount:,.0f} cut)",
                tone="danger",
            )
        else:
            w_over = render_card(
                "Remaining Budget",
                f'<div class="dss-value dss-pos">€{new_headroom:,.0f} / wk</div>',
                f"Within cap (<b>{100 - new_cap_pct:.1f}%</b> headroom remaining)",
                tone="warn" if new_cap_pct >= warn_cap_pct else "ok",
            )
        w_status = render_card(
            "What-If Status",
            f'<span class="dss-badge dss-badge--{sim_tone}">{sim_status_label}</span>',
            sim_status_sub,
            tone=sim_tone,
        )
        st.markdown(f'<div class="dss-grid">{w_usage}{w_over}{w_status}</div>', unsafe_allow_html=True)

        # Row 2: New OVR | Overpaid Change | Transfer Summary
        ovr_cls = "dss-pos" if xi_delta > 0 else ("dss-neg" if xi_delta < 0 else "dss-muted")
        xi_in = sim_xi.names - base_xi.names
        xi_out = base_xi.names - sim_xi.names
        name_of = dict(zip(pd.concat([base_squad, sim_squad])["player_id"], pd.concat([base_squad, sim_squad])["short_name"]))
        xi_change_txt = ""
        if xi_in or xi_out:
            xi_change_txt = (
                "<br>In: " + html.escape(", ".join(name_of[p] for p in xi_in) or "–")
                + " &nbsp;|&nbsp; Out: " + html.escape(", ".join(name_of[p] for p in xi_out) or "–")
            )
        w_ovr = render_card(
            f"What-If Starting XI Rating ({formation})",
            f'<div class="dss-value">{sim_xi.rating:.2f}</div>',
            f'Base: {base_xi.rating:.2f} &nbsp;|&nbsp; Delta: <span class="{ovr_cls}">{xi_delta:+.2f} OVR</span>'
            + (f" &nbsp;|&nbsp; <b>{sim_xi.out_of_position} out of position</b>" if sim_xi.out_of_position else "")
            + (f" &nbsp;|&nbsp; <b>only {sim_xi.size} players</b>" if sim_xi.size < 11 else "")
            + xi_change_txt,
            tone="ok" if xi_delta > 0 else ("warn" if xi_delta < 0 else "neutral"),
        )
        op_cls = "dss-pos" if overpaid_delta < 0 else ("dss-neg" if overpaid_delta > 0 else "dss-muted")
        w_op = render_card(
            "Overpaid Players (After What-If)",
            f'<div class="dss-value">{len(sim_overpaid)} / {len(sim_squad)} players</div>',
            f'Overpay: <b>+€{sim_overpay_eur:,.0f}/wk</b> &nbsp;|&nbsp; vs Base: <span class="{op_cls}">{overpaid_delta:+d}</span>',
            tone="danger" if len(sim_overpaid) >= 8 else ("warn" if len(sim_overpaid) > 0 else "ok"),
        )
        changes_txt = f"Sold: <b>{len(sold_ids)}</b> &nbsp;|&nbsp; Bought: <b>{len(bought_ids)}</b>"
        if wage_adj_pct != 0:
            changes_txt += f" &nbsp;|&nbsp; Adj: <b>{wage_adj_pct:+d}%</b>"
        w_sum = render_card(
            "What-If Squad Summary",
            f'<div class="dss-value">{len(sim_squad)} players</div>',
            changes_txt,
            tone="info" if has_changes else "neutral",
        )
        st.markdown(f'<div class="dss-grid">{w_ovr}{w_op}{w_sum}</div>', unsafe_allow_html=True)

        # Row 3: Transfer fees | Amortisation | Annual cost (P&L view)
        spend_tone = "danger" if fin.net_spend > transfer_budget else ("ok" if fin.net_spend <= 0 else "info")
        w_fee = render_card(
            "Net Transfer Spend",
            f'<div class="dss-value">{eur_m(fin.net_spend)}</div>',
            f"Paid {eur_m(fin.fees_paid)} &nbsp;|&nbsp; Received {eur_m(fin.fees_received)} &nbsp;|&nbsp; "
            f"Budget left {eur_m(transfer_budget - fin.net_spend)}",
            tone=spend_tone,
        )
        w_amort = render_card(
            "Amortisation of New Signings",
            f'<div class="dss-value">{eur_m(fin.amortisation_per_year)} / yr</div>',
            f"Fees {eur_m(fin.fees_paid)} spread over <b>{contract_years} yrs</b> (straight-line)",
            tone="neutral",
        )
        cost_cls = "dss-neg" if fin.cost_change_per_year > 0 else ("dss-pos" if fin.cost_change_per_year < 0 else "dss-muted")
        w_cost = render_card(
            "Annual Cost Change (wages + amortisation)",
            f'<div class="dss-value"><span class="{cost_cls}">{"+" if fin.cost_change_per_year > 0 else ""}{eur_m(fin.cost_change_per_year)}</span> / yr</div>',
            f"Wages {eur_m(fin.wage_change_per_year)}/yr &nbsp;+&nbsp; amortisation {eur_m(fin.amortisation_per_year)}/yr",
            tone="warn" if fin.cost_change_per_year > 0 else ("ok" if fin.cost_change_per_year < 0 else "neutral"),
        )
        st.markdown(f'<div class="dss-grid">{w_fee}{w_amort}{w_cost}</div>', unsafe_allow_html=True)
        st.caption(
            "Sale fees are cash in; the original fees paid for current players are not in the data, "
            "so their remaining book value (and profit on sale) cannot be computed."
        )

        if len(sold_squad) or len(bought_squad):
            st.markdown("#### Transfer Ledger")
            ledger = pd.concat([
                sold_squad.assign(
                    deal="Sale", fee_eur=-sale_fees(sold_squad, terms), amortisation_per_year_eur=0.0,
                    seasons_left=seasons_left(sold_squad["contract_end"]),
                ),
                bought_squad.assign(
                    deal="Purchase", fee_eur=purchase_fees(bought_squad, terms),
                    amortisation_per_year_eur=annual_amortisation(purchase_fees(bought_squad, terms), terms),
                    seasons_left=seasons_left(bought_squad["contract_end"]),
                ),
            ], ignore_index=True)
            ledger_view = ledger[["deal", "short_name", "club_name", "overall", "age", "value_eur", "seasons_left",
                                  "fee_eur", "amortisation_per_year_eur", "wage_eur"]]
            cfg = money_config(ledger_view)
            cfg["deal"] = st.column_config.TextColumn("deal", width="small")
            cfg["fee_eur"] = st.column_config.NumberColumn(
                "fee_eur", format="localized", help="Positive = fee paid, negative = fee received"
            )
            cfg["amortisation_per_year_eur"] = st.column_config.NumberColumn("amortisation/yr", format="localized")
            st.dataframe(ledger_view, width="stretch", hide_index=True, column_config=cfg)

        st.markdown(f"#### What-If Starting XI ({formation})")
        render_xi_table(sim_xi_df, extra_cols=["source"])

        st.markdown("#### Simulated Squad Table")
        sim_cols = [
            "short_name", "source", "primary_pos", "age", "overall", "potential",
            "wage_eur", "fair_wage_eur", "wage_diff_eur", "wage_ratio", "wage_status",
        ]
        st.dataframe(
            sim_squad[sim_cols].sort_values("wage_diff_eur", ascending=False),
            width="stretch",
            hide_index=True,
            column_config=money_config(sim_squad[sim_cols]),
        )
        report = sim_squad[["player_id", "club_name"] + sim_cols + ["value_eur", "contract_end"]].copy()
        report["in_starting_xi"] = report["player_id"].isin(sim_xi.names)
        report["transfer_fee_eur"] = 0.0
        is_new = report["source"] == "New Signing"
        report.loc[is_new, "transfer_fee_eur"] = purchase_fees(report[is_new], terms).values
        report["amortisation_per_year_eur"] = annual_amortisation(report["transfer_fee_eur"], terms)
        report["decision_status"] = sim_status_label
        report["net_transfer_spend_eur"] = fin.net_spend
        st.download_button(
            "Download decision report (CSV)",
            report.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"whatif_{selected_club.replace(' ', '_')}.csv",
            mime="text/csv",
            help="Implementation stage: hand the approved squad plan to the board / finance team.",
        )

    # ==================== TAB 3: SENSITIVITY & GOAL SEEKING ====================
    with tab_sens:
        render_sensitivity_tab(
            selected_club, base_squad, market_pool, model_info,
            base_wage, wage_cap, warn_cap_pct, overpaid_ratio, underpaid_ratio,
            formation, terms, transfer_budget,
        )

    # ==================== TAB 4: ML MODEL METRICS ====================
    with tab_ml:
        st.subheader("Ridge Regression Model (Log-Wage Target)")
        m = model_info["metrics"]
        m_cards = (
            render_card(
                "R² (Log-Wage)",
                f'<div class="dss-value">{m["r2_log"]:.4f}</div>',
                f"Explains {m['r2_log'] * 100:.1f}% of log-wage variance",
                tone="ok",
            )
            + render_card(
                "R² (Actual EUR)",
                f'<div class="dss-value">{m["r2_eur"]:.4f}</div>',
                f"Explains {m['r2_eur'] * 100:.1f}% of weekly EUR wages",
                tone="info",
            )
            + render_card(
                "Test MAE",
                f'<div class="dss-value">€{m["mae_eur"]:,.0f} / wk</div>',
                f"Evaluated on {m['test_samples']} held-out EPL players",
                tone="neutral",
            )
        )
        st.markdown(f'<div class="dss-grid">{m_cards}</div>', unsafe_allow_html=True)

        coef_df = pd.DataFrame({
            "Feature": model_info["features"],
            "Standardized Weight": model_info["coefficients"],
        }).sort_values("Standardized Weight", ascending=False)

        bar = (
            alt.Chart(coef_df)
            .mark_bar()
            .encode(
                x=alt.X("Standardized Weight:Q"),
                y=alt.Y("Feature:N", sort="-x"),
                color=alt.condition(
                    alt.datum["Standardized Weight"] > 0,
                    alt.value("#2ecc71"),
                    alt.value("#e74c3c"),
                ),
            )
            .configure(font="Times New Roman")
        )
        st.altair_chart(bar, width="stretch")
        st.caption(f"Trained on 80% / Evaluated on {m['test_samples']} EPL players (20% test set), alpha={model_info['alpha']}.")

        comparison = model_info.get("model_comparison")
        if comparison:
            st.markdown("#### Model comparison (5-fold cross-validation, R² on log-wage)")
            comp_df = pd.DataFrame([
                {"Model": name, "CV R² (mean)": v["cv_r2_mean"], "CV R² (std)": v["cv_r2_std"]}
                for name, v in comparison.items()
            ])
            st.dataframe(comp_df, width="stretch", hide_index=True)
            st.caption(
                "Ridge is kept in the DSS because its weights can be explained to managers; "
                "the non-linear benchmark gains little accuracy, and the baseline shows the model adds real value."
            )


if __name__ == "__main__":
    main()

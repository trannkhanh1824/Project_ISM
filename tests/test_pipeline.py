"""Automated checks for the data pipeline, the DSS model base and the Streamlit app.

Run from the project folder:  python -m pytest -q
"""

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dss_logic import (  # noqa: E402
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
from preprocess import EPLDataPreprocessor  # noqa: E402
from train import FairWageTrainer  # noqa: E402


# ------------------------------------------------------------------ fixtures
@pytest.fixture(scope="session")
def built(tmp_path_factory):
    """Run preprocess + train once in a temp folder and return the three tables."""
    d = tmp_path_factory.mktemp("build")
    shutil.copy(ROOT / "epl_players_fc24.csv", d / "epl_players_fc24.csv")
    pre = EPLDataPreprocessor(str(d / "epl_players_fc24.csv"), str(d / "pre.csv")).run()
    FairWageTrainer(
        input_path=str(d / "pre.csv"),
        scored_output_path=str(d / "scored.csv"),
        weights_output_path=str(d / "w.json"),
    ).run()
    raw = pd.read_csv(d / "epl_players_fc24.csv")
    scored = pd.read_csv(d / "scored.csv")
    return raw, pre, scored


def squad(rows):
    """Small hand-made squad: rows of (id, pos_group, overall)."""
    return pd.DataFrame(
        [{"player_id": i, "short_name": f"P{i}", "pos_group": g, "overall": o, "potential": o,
          "value_eur": 10_000_000, "contract_end": 2027, "club_position": "SUB"} for i, g, o in rows]
    )


# ------------------------------------------------------------ preprocess.py
def test_preprocess_keeps_every_player(built):
    raw, pre, _ = built
    assert len(pre) == len(raw) == 623
    assert pre["player_id"].is_unique
    assert pre.isna().sum().sum() == 0


def test_preprocess_values_match_raw(built):
    raw, pre, _ = built
    m = raw.merge(pre, on="player_id", suffixes=("_raw", ""))
    for col in ["age", "overall", "potential", "wage_eur", "value_eur"]:
        assert (m[f"{col}_raw"] == m[col]).all(), col
    assert (m["club_contract_valid_until_year"] == m["contract_end"]).all()
    assert (m["player_positions"].str.split(",").str[0].str.strip() == m["primary_pos"]).all()


def test_preprocess_features(built):
    _, pre, _ = built
    assert (pre["growth_gap"] == pre["potential"] - pre["overall"]).all()
    assert (pre["age_curve"] == (pre["age"] - 27) ** 2).all()
    assert np.allclose(pre["log_wage"], np.log(pre["wage_eur"]), atol=1e-6)
    dummies = pre[["is_DEF", "is_MID", "is_FWD"]]
    assert (dummies.sum(axis=1) == (pre["pos_group"] != "GK").astype(int)).all()


def test_position_groups(built):
    _, pre, _ = built
    expected = {"GK": {"GK"}, "DEF": {"CB", "RB", "LB", "LWB", "RWB"},
                "MID": {"CM", "CDM", "CAM", "RM", "LM"}, "FWD": {"ST", "CF", "LW", "RW"}}
    for group, positions in expected.items():
        assert set(pre.loc[pre["pos_group"] == group, "primary_pos"]) <= positions


def test_unknown_position_raises():
    with pytest.raises(ValueError):
        EPLDataPreprocessor._map_pos_group("XYZ")


def test_every_club_has_official_xi(built):
    _, pre, _ = built
    starters = pre[~pre["club_position"].isin(["SUB", "RES"])]
    assert (starters.groupby("club_name").size() == 11).all()


# ------------------------------------------------------------------ train.py
def test_model_quality(built):
    _, _, scored = built
    assert {"fair_wage_eur", "wage_ratio", "wage_status"} <= set(scored.columns)
    assert (scored["fair_wage_eur"] > 0).all()
    assert set(scored["wage_status"]) <= {"Overpaid", "Fair", "Underpaid"}
    ratio = scored["wage_eur"] / scored["fair_wage_eur"]
    assert np.allclose(ratio.round(3), scored["wage_ratio"])


def test_trainer_metrics(tmp_path):
    shutil.copy(ROOT / "epl_players_fc24.csv", tmp_path / "raw.csv")
    EPLDataPreprocessor(str(tmp_path / "raw.csv"), str(tmp_path / "pre.csv")).run()
    _, metrics = FairWageTrainer(
        input_path=str(tmp_path / "pre.csv"),
        scored_output_path=str(tmp_path / "s.csv"),
        weights_output_path=str(tmp_path / "w.json"),
    ).run()
    assert metrics["r2_log"] > 0.85
    assert metrics["test_samples"] == 125


# ------------------------------------------------------------- starting XI
def test_best_xi_picks_top_players_per_line():
    rows = [(1, "GK", 80), (2, "GK", 70)]
    rows += [(10 + i, "DEF", 70 + i) for i in range(6)]
    rows += [(20 + i, "MID", 70 + i) for i in range(5)]
    rows += [(30 + i, "FWD", 70 + i) for i in range(4)]
    xi = best_xi(squad(rows), "4-3-3")
    assert len(xi) == 11 and not xi["out_of_position"].any()
    assert set(xi["player_id"]) == {1, 12, 13, 14, 15, 22, 23, 24, 31, 32, 33}


def test_best_xi_fills_short_line_out_of_position():
    rows = [(1, "GK", 80)] + [(10 + i, "DEF", 75) for i in range(6)] + \
           [(20 + i, "MID", 75) for i in range(4)] + [(30, "FWD", 90)]
    xi = best_xi(squad(rows), "4-3-3")
    assert len(xi) == 11
    assert xi["out_of_position"].sum() == 2
    summary = xi_summary(squad(rows), "4-3-3")
    assert summary.rating == pytest.approx((80 + 4 * 75 + 3 * 75 + 90 + 2 * (75 - 5)) / 11)


def test_xi_without_goalkeeper_is_penalised():
    rows = [(10 + i, "DEF", 80) for i in range(6)] + [(20 + i, "MID", 80) for i in range(5)] + \
           [(30 + i, "FWD", 80) for i in range(4)]
    s = xi_summary(squad(rows), "4-3-3")
    assert s.size == 10 and s.rating < 80


def test_best_xi_tracks_official_lineups(built):
    """Algorithmic XI rating should track the official FC 24 line-up across clubs."""
    _, _, scored = built
    official, algo = [], []
    for _, sq in scored.groupby("club_name"):
        f = infer_formation(sq)
        official.append(sq[~sq["club_position"].isin(["SUB", "RES"])]["overall"].mean())
        algo.append(xi_summary(sq, f).rating)
    assert np.corrcoef(official, algo)[0, 1] > 0.95


def test_infer_formation(built):
    _, _, scored = built
    assert infer_formation(scored[scored["club_name"] == "Arsenal"]) == "4-3-3"
    assert infer_formation(scored[scored["club_name"] == "Chelsea"]) == "5-3-2"
    assert all(sum(f.values()) == 11 for f in FORMATIONS.values())


# -------------------------------------------------------- transfer finance
def test_fees_and_amortisation():
    terms = TransferTerms(buy_premium_pct=10, sell_pct=90, expiring_discount_pct=50, contract_years=4)
    bought = pd.DataFrame({"value_eur": [40_000_000], "contract_end": [2027]})
    sold = pd.DataFrame({"value_eur": [20_000_000, 20_000_000], "contract_end": [2024, 2026]})
    assert purchase_fees(bought, terms).iloc[0] == 44_000_000
    # contract ending 2024 (1 season left) gets the extra 50% discount
    assert list(sale_fees(sold, terms)) == [9_000_000, 18_000_000]
    assert annual_amortisation(purchase_fees(bought, terms), terms).iloc[0] == 11_000_000
    assert list(seasons_left(sold["contract_end"])) == [1, 3]

    s = transfer_summary(sold, bought, terms, wage_change_per_week=10_000)
    assert s.fees_paid == 44_000_000 and s.fees_received == 27_000_000
    assert s.net_spend == 17_000_000
    assert s.amortisation_per_year == 11_000_000
    assert s.cost_change_per_year == 10_000 * 52 + 11_000_000


def test_no_deals_costs_nothing():
    empty = pd.DataFrame(columns=["value_eur", "contract_end"])
    s = transfer_summary(empty, empty, TransferTerms(), wage_change_per_week=0)
    assert s.net_spend == 0 and s.cost_change_per_year == 0


# ----------------------------------------------------------- Streamlit app
@pytest.fixture(scope="module")
def app_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("app")
    for f in ["app.py", "dss_logic.py", "preprocess.py", "train.py", "epl_players_fc24.csv"]:
        shutil.copy(ROOT / f, d / f)
    return d


def run_app(app_dir):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(app_dir / "app.py"), default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_app_builds_from_fresh_clone(app_dir):
    at = run_app(app_dir)  # no scored CSV / weights yet: the app must build them
    assert (app_dir / "epl_players_scored.csv").exists()
    assert [t.label for t in at.tabs] == [
        "1. Base Club Overview", "2. What-If Simulator", "3. Sensitivity & Goal Seeking", "4. ML Model Metrics",
    ]


def test_buying_duplicate_name_adds_one_player(app_dir):
    at = run_app(app_dir)
    buy = next(m for m in at.multiselect if m.label.startswith("Buy"))
    target = next(o for o in buy.options if "Chukwuemeka (Chelsea)" in o)
    buy.select(target).run()
    assert not at.exception
    xi_and_squad = [d.value for d in at.dataframe if "source" in d.value.columns and "wage_status" in d.value.columns]
    sim = xi_and_squad[0]
    assert (sim["source"] == "New Signing").sum() == 1


def test_transfer_over_budget_is_flagged(app_dir):
    at = run_app(app_dir)
    at.sidebar.expander[1].slider[0].set_value(0).run()  # transfer budget = 0
    buy = next(m for m in at.multiselect if m.label.startswith("Buy"))
    buy.select(buy.options[0]).run()  # most expensive top-rated player
    html_blocks = " ".join(m.value for m in at.markdown)
    assert "OVER TRANSFER BUDGET" in html_blocks or "OVER BUDGET" in html_blocks

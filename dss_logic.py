"""Decision logic for the DSS model base: starting XI quality and transfer finance.

Kept separate from app.py so it can be unit-tested without Streamlit.
"""

from dataclasses import dataclass

import pandas as pd

# FC 24 data describes the 2023/24 season, so a contract ending in 2024 has 1 season left.
SEASON_START_YEAR = 2023

# Slots per position group (GK, DEF, MID, FWD). Wide midfielders (LM/RM) and
# attacking midfielders (CAM) are MID; wingers (LW/RW) are FWD, as in preprocess.py.
FORMATIONS: dict[str, dict[str, int]] = {
    "4-3-3": {"GK": 1, "DEF": 4, "MID": 3, "FWD": 3},
    "4-4-2": {"GK": 1, "DEF": 4, "MID": 4, "FWD": 2},
    "4-5-1": {"GK": 1, "DEF": 4, "MID": 5, "FWD": 1},
    "3-5-2": {"GK": 1, "DEF": 3, "MID": 5, "FWD": 2},
    "3-4-3": {"GK": 1, "DEF": 3, "MID": 4, "FWD": 3},
    "5-3-2": {"GK": 1, "DEF": 5, "MID": 3, "FWD": 2},
}


# ---------------------------------------------------------------- starting XI
def best_xi(squad: pd.DataFrame, formation: str = "4-3-3") -> pd.DataFrame:
    """Pick the highest-rated XI for a formation.

    Each line is filled with its best players by `overall`. If a line is short
    (e.g. after selling every striker), the gap is filled with the best remaining
    outfield player, marked `out_of_position=True`. A goalkeeper slot is only ever
    filled by a goalkeeper; if there is none, the XI has fewer than 11 players.
    """
    slots = FORMATIONS[formation]
    pool = squad.sort_values(["overall", "potential"], ascending=False)
    picked, short = [], 0
    for group, n in slots.items():
        line = pool[pool["pos_group"] == group].head(n)
        picked.append(line.assign(xi_line=group, out_of_position=False))
        if group != "GK":
            short += n - len(line)
    xi = pd.concat(picked)
    if short > 0:
        rest = pool[(pool["pos_group"] != "GK") & (~pool["player_id"].isin(xi["player_id"]))].head(short)
        xi = pd.concat([xi, rest.assign(xi_line=rest["pos_group"], out_of_position=True)])
    return xi.reset_index(drop=True)


@dataclass
class XISummary:
    rating: float          # mean OVR of the XI (out-of-position players count 5 OVR lower)
    size: int              # 11 unless the squad cannot field a full team
    out_of_position: int
    names: set


OUT_OF_POSITION_PENALTY = 5


def xi_summary(squad: pd.DataFrame, formation: str = "4-3-3") -> XISummary:
    xi = best_xi(squad, formation)
    if xi.empty:
        return XISummary(0.0, 0, 0, set())
    effective = xi["overall"] - OUT_OF_POSITION_PENALTY * xi["out_of_position"].astype(int)
    # Missing players count as 0 so an incomplete XI is clearly penalised.
    rating = float(effective.sum() / 11)
    return XISummary(rating, len(xi), int(xi["out_of_position"].sum()), set(xi["player_id"]))


# ------------------------------------------------------------ transfer finance
@dataclass
class TransferTerms:
    buy_premium_pct: float = 0.0        # fee paid = market value x (1 + premium)
    sell_pct: float = 100.0             # fee received = market value x sell_pct
    expiring_discount_pct: float = 30.0  # extra discount when <= 1 season is left on the contract
    contract_years: int = 5             # length of new signings' contracts = amortisation period


def seasons_left(contract_end: pd.Series) -> pd.Series:
    return (contract_end - SEASON_START_YEAR).clip(lower=0)


def purchase_fees(bought: pd.DataFrame, terms: TransferTerms) -> pd.Series:
    return (bought["value_eur"] * (1 + terms.buy_premium_pct / 100.0)).round()


def sale_fees(sold: pd.DataFrame, terms: TransferTerms) -> pd.Series:
    base = sold["value_eur"] * terms.sell_pct / 100.0
    expiring = seasons_left(sold["contract_end"]) <= 1
    return (base * (1 - expiring * terms.expiring_discount_pct / 100.0)).round()


def annual_amortisation(fees: pd.Series, terms: TransferTerms) -> pd.Series:
    """Straight-line amortisation: the fee is spread evenly over the contract."""
    return (fees / max(terms.contract_years, 1)).round()


@dataclass
class TransferSummary:
    fees_paid: float
    fees_received: float
    net_spend: float
    amortisation_per_year: float   # new signings only
    wage_change_per_year: float
    cost_change_per_year: float    # wages + amortisation, the P&L view


def transfer_summary(
    sold: pd.DataFrame,
    bought: pd.DataFrame,
    terms: TransferTerms,
    wage_change_per_week: float,
) -> TransferSummary:
    paid = float(purchase_fees(bought, terms).sum()) if len(bought) else 0.0
    received = float(sale_fees(sold, terms).sum()) if len(sold) else 0.0
    amort = float(annual_amortisation(purchase_fees(bought, terms), terms).sum()) if len(bought) else 0.0
    wage_year = wage_change_per_week * 52
    return TransferSummary(
        fees_paid=paid,
        fees_received=received,
        net_spend=paid - received,
        amortisation_per_year=amort,
        wage_change_per_year=wage_year,
        cost_change_per_year=wage_year + amort,
    )


def infer_formation(squad: pd.DataFrame, default: str = "4-3-3") -> str:
    """Formation of the club's FC 24 starting line-up (club_position not SUB/RES), if it is a known shape."""
    starters = squad[~squad["club_position"].isin(["SUB", "RES"])]
    counts = starters["pos_group"].value_counts()
    for name, slots in FORMATIONS.items():
        if all(int(counts.get(g, 0)) == n for g, n in slots.items()):
            return name
    return default

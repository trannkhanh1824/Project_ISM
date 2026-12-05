"""Step 0 of the pipeline: build epl_players_fc24.csv from the raw Kaggle file.

Source: "EA Sports FC 24 complete player dataset" (Stefano Leone, Kaggle)
https://www.kaggle.com/datasets/stefanoleone992/ea-sports-fc-24-complete-player-dataset

The raw male_players.csv (~180,000 rows, FIFA 15 to FC 24) is too large to keep in
the repository, so this script documents exactly how the 623-row EPL subset was made:
  * fifa_version == 24  -> the FC 24 edition only (one row per player)
  * league_id == 13     -> English Premier League (league_name "Premier League" alone
                           also matches the Ukrainian league, id 332)

Usage:
    python extract_epl.py --input path/to/male_players.csv
"""

import argparse

import pandas as pd

KEEP_COLS = [
    "player_id", "short_name", "long_name", "club_name", "player_positions",
    "club_position", "age", "overall", "potential", "wage_eur", "value_eur",
    "international_reputation", "club_contract_valid_until_year", "nationality_name",
]
FC_VERSION = 24
EPL_LEAGUE_ID = 13


def extract(input_path: str, output_path: str = "epl_players_fc24.csv") -> pd.DataFrame:
    raw = pd.read_csv(input_path, low_memory=False)
    epl = raw[(raw["fifa_version"] == FC_VERSION) & (raw["league_id"] == EPL_LEAGUE_ID)]
    epl = epl[KEEP_COLS].reset_index(drop=True)
    epl["club_contract_valid_until_year"] = epl["club_contract_valid_until_year"].astype("Int64")
    epl.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"Saved {len(epl)} EPL players from {epl['club_name'].nunique()} clubs to {output_path}")
    return epl


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract the EPL FC 24 subset from male_players.csv")
    parser.add_argument("--input", default="male_players.csv", help="Path to the raw Kaggle male_players.csv")
    parser.add_argument("--output", default="epl_players_fc24.csv")
    args = parser.parse_args()
    extract(args.input, args.output)

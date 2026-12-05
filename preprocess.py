import numpy as np
import pandas as pd


POS_GROUPS = {
    "GK": {"GK"},
    "DEF": {"CB", "RB", "LB", "LWB", "RWB"},
    "MID": {"CM", "CDM", "CAM", "RM", "LM"},
    "FWD": {"ST", "CF", "LW", "RW"},
}


class EPLDataPreprocessor:
    """Modular preprocessing pipeline for the EPL FC 24 player dataset."""

    CORE_COLS = ["age", "overall", "potential", "wage_eur", "value_eur", "club_contract_valid_until_year"]
    OUT_COLS = [
        "player_id", "short_name", "club_name", "primary_pos", "pos_group",
        "age", "overall", "potential", "growth_gap", "age_curve",
        "is_DEF", "is_MID", "is_FWD", "wage_eur", "log_wage",
        # Finance and line-up fields used by the DSS (not model features)
        "value_eur", "contract_end", "club_position",
    ]

    def __init__(
        self,
        input_path: str = "epl_players_fc24.csv",
        output_path: str = "epl_players_preprocessed.csv",
    ):
        self.input_path = input_path
        self.output_path = output_path

    @staticmethod
    def _map_pos_group(pos: str) -> str:
        for group, positions in POS_GROUPS.items():
            if pos in positions:
                return group
        # Fail loudly instead of silently labelling an unknown position as a forward.
        raise ValueError(f"Unknown position code: {pos!r}")

    def load_data(self) -> pd.DataFrame:
        return pd.read_csv(self.input_path)

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        cleaned = df.drop_duplicates(subset=["player_id"]).dropna(subset=self.CORE_COLS).copy()
        return cleaned[cleaned["wage_eur"] > 0].copy()

    def encode_positions(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["primary_pos"] = df["player_positions"].astype(str).str.split(",").str[0].str.strip()
        df["pos_group"] = df["primary_pos"].apply(self._map_pos_group)
        df["is_DEF"] = (df["pos_group"] == "DEF").astype(int)
        df["is_MID"] = (df["pos_group"] == "MID").astype(int)
        df["is_FWD"] = (df["pos_group"] == "FWD").astype(int)
        # FC 24 line-up slot (GK, LCB, ST...; SUB/RES = not in the starting XI)
        df["club_position"] = df["club_position"].fillna("RES").astype(str).str.strip()
        return df

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["growth_gap"] = df["potential"] - df["overall"]
        df["age_curve"] = (df["age"] - 27) ** 2
        df["contract_end"] = df["club_contract_valid_until_year"].astype(int)
        return df

    def transform_target(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["log_wage"] = np.log(df["wage_eur"]).round(6)
        return df

    def export_data(self, df: pd.DataFrame) -> pd.DataFrame:
        out_df = df[self.OUT_COLS].copy()
        out_df["wage_eur"] = out_df["wage_eur"].astype(int)
        out_df["value_eur"] = out_df["value_eur"].astype(int)
        out_df.to_csv(self.output_path, index=False, encoding="utf-8-sig")
        print(f"Saved {len(out_df)} preprocessed rows to {self.output_path}")
        return out_df

    def run(self) -> pd.DataFrame:
        df = self.load_data()
        df = self.clean_data(df)
        df = self.encode_positions(df)
        df = self.engineer_features(df)
        df = self.transform_target(df)
        return self.export_data(df)


if __name__ == "__main__":
    EPLDataPreprocessor().run()

# EPL Football Wage & Transfer Decision Support System

Final project for **Information Systems Management (ISM)**, built on *Management Information Systems: Managing the Digital Firm* by Kenneth C. Laudon and Jane P. Laudon.

**Topic 1: Build a decision support system.**

The app helps a Premier League club decide which players to keep, sell or sign so that wages and transfer spending stay within budget without weakening the starting XI. It compares each player's actual wage with a *fair wage* estimated by a machine learning model, prices transfers with fees and contract amortisation, and lets the user test plans before committing to them.

## 1. The business problem

Wages are the largest cost line for a Premier League club, and overpaying players is hard to reverse once a contract is signed. A sporting director or finance manager needs to answer questions such as:

- Are we within our wage budget, and how much room is left?
- Which players are paid well above what their rating, age and position justify?
- If we sell player A and sign player B, what happens to the wage bill, the transfer budget, the annual cost and the starting XI?
- How much do we need to cut to reach a target budget level?

These are **semistructured decisions** (Laudon, Ch. 12): part of the problem can be calculated (wages, ratings, budget), but the final choice still needs managerial judgement (dressing room, tactics, contract terms). That is exactly the kind of decision a DSS is designed to support rather than automate.

## 2. How the system maps to the course (Laudon & Laudon, Chapter 12)

| Course concept | Where it appears in the project |
|---|---|
| DSS database | `epl_players_fc24.csv`: 623 Premier League players from EA Sports FC 24 (age, rating, potential, position, weekly wage) |
| DSS model base | Ridge regression on log(wage) in `train.py`; best-XI model and transfer-finance model (fees, amortisation) in `dss_logic.py`; decision rules (Overpaid / Fair / Underpaid, wage cap, transfer budget, XI quality) in `app.py` |
| DSS user interface | Streamlit dashboard (`app.py`) that managers can use without writing code |
| Simon's stage 1: Intelligence | Tab 1 *Base Club Overview*: wage bill vs. budget, overpaid players, scatter of actual vs. fair wage |
| Simon's stage 2: Design | Tab 2 *What-If Simulator* and Tab 3 *Sensitivity & Goal Seeking*: build and compare alternatives |
| Simon's stage 3: Choice | Decision engine badge: RECOMMENDED / WEAKER XI / HEALTHY / NEAR CAP / OVER BUDGET / OVER TRANSFER BUDGET |
| Simon's stage 4: Implementation | Download the approved squad plan as a CSV decision report |
| What-if analysis | Sell/buy players and change all wages by ±20%, then see budget usage, net transfer spend, amortisation, annual cost and the new starting XI |
| Sensitivity analysis | How budget usage reacts to wage changes; how the Overpaid list depends on the threshold; how the XI rating changes by formation; how a player's fair wage reacts to ±5 rating points |
| Goal seeking (backward sensitivity) | Pick a target budget usage; the app works out the wage cut needed, or which overpaid players to release (with sale income and XI impact), and lists signings that would start and fit both budgets |
| Business intelligence and analytics | KPI cards, charts and model metrics used by middle and senior management |
| Data quality (Ch. 6) | Duplicate removal, missing-value checks, reproducible extraction from the raw Kaggle file |

## 3. Data

- **Source:** [EA Sports FC 24 complete player dataset](https://www.kaggle.com/datasets/stefanoleone992/ea-sports-fc-24-complete-player-dataset) (Stefano Leone, Kaggle), file `male_players.csv`.
- **Subset:** FC 24 edition (`fifa_version == 24`) and English Premier League (`league_id == 13`), giving **623 players from 20 clubs**. Note that filtering on `league_name == "Premier League"` alone also returns the Ukrainian Premier League (id 332).
- **Wages** are weekly, in euros, as estimated by EA Sports. They are game estimates, not official contract figures (see Limitations).
- **Market value** (`value_eur`) is used as the basis for transfer fees; **contract end year** (`club_contract_valid_until_year`) gives seasons left (FC 24 = 2023/24, so a 2024 contract has one season left); **`club_position`** is the FC 24 line-up slot (SUB/RES = not starting), used to set each club's default formation and to validate the best-XI model.
- **Club budgets are not public**, so the default weekly budget is 105% of the club's current wage bill. The user can change it in the sidebar.

## 4. Pipeline

```
male_players.csv (Kaggle, not in repo)
        │  extract_epl.py      filter FC 24 + Premier League, keep 14 columns
        ▼
epl_players_fc24.csv           623 rows (in repo)
        │  preprocess.py       clean, map positions to GK/DEF/MID/FWD, engineer features, log(wage),
        │                      keep value / contract end / line-up slot for the DSS
        ▼
epl_players_preprocessed.csv   (generated)
        │  train.py            Ridge regression, 80/20 test split + 5-fold CV, score every player
        ▼
epl_players_scored.csv + model_weights.json
        │  app.py + dss_logic.py   Streamlit DSS (best XI, transfer finance, decision rules)
        ▼
Dashboard
```

`app.py` rebuilds the generated files automatically if they are missing or older than the inputs, so a fresh clone works with a single command.

### Model

- **Target:** `log(wage_eur)`. Wages are heavily right-skewed (median €40,000/week, max €350,000/week), so the log scale gives a more linear relationship.
- **Features:** `overall`, `potential`, `age`, `age_curve = (age − 27)²` (wages peak around 27), and position dummies `is_DEF`, `is_MID`, `is_FWD` (goalkeeper is the reference group).
- **Algorithm:** standardised features + Ridge regression (alpha = 1). A linear model was chosen because its weights can be explained to a manager, which matters for a DSS.
- **Fair wage:** `exp(predicted log-wage)`. A player is labelled **Overpaid** if actual / fair ≥ 1.25 and **Underpaid** if ≤ 0.80. Both thresholds can be changed in the app.

### Results

| Metric | Value |
|---|---|
| R² on log-wage (20% test set, 125 players) | 0.911 |
| R² on wage in EUR (test set) | 0.865 |
| MAE (test set) | €11,198 per week |
| 5-fold CV R², Ridge | 0.911 ± 0.012 |
| 5-fold CV R², baseline (always predict the mean) | −0.003 |
| 5-fold CV R², Gradient Boosting (benchmark) | 0.923 ± 0.007 |

The model clearly beats the naive baseline. Gradient Boosting is only about 1 point of R² better, which does not justify losing the interpretability of the linear model. Current rating (`overall`) has by far the largest weight, and the negative `age_curve` weight confirms that wages fall for players far from the peak age.

With the default thresholds, 346 players are Fair, 153 Overpaid and 124 Underpaid.

### Squad quality: the starting XI

Averaging the whole squad treats a 17-year-old reserve the same as the first-choice striker. The DSS instead rates the **best starting XI** for a formation (4-3-3, 4-4-2, 4-5-1, 3-5-2, 3-4-3 or 5-3-2):

- Each line (GK, DEF, MID, FWD) is filled with its highest-rated players.
- If a line runs short (for example after selling every striker), the best remaining outfield player fills the slot "out of position" and counts 5 OVR lower. A missing goalkeeper is never replaced and counts as 0, so an incomplete XI is clearly penalised.
- XI rating = (sum of the 11 effective ratings) / 11. Each club's default formation is the shape of its FC 24 line-up.

**Validation:** across the 20 clubs, the algorithm's XI rating correlates **0.987** with the average rating of the official FC 24 starting line-ups, against **0.836** for the whole-squad average. On average 7.6 of the 11 players are the same.

### Transfer fees and contract amortisation

| Item | Rule (all parameters adjustable in the sidebar) |
|---|---|
| Fee paid | Market value × (1 + premium); default premium 0% |
| Fee received | Market value × sale %; default 100%, minus an extra 30% if the player has one season or less left on his contract |
| Amortisation | Straight-line over the new contract: fee / contract years (default 5 years) |
| Net transfer spend | Fees paid − fees received, checked against the transfer budget (default €100m) |
| Annual cost change | Change in wages × 52 + amortisation of new signings |

Example (Manchester United, defaults): selling Casemiro (OVR 89, €72.0m) and signing Declan Rice (OVR 85, €63.0m) gives a net spend of −€9.0m and saves €110,000/week in wages. But Rice's fee adds €12.6m/year of amortisation, so annual cost still rises by €6.9m, and the XI rating falls by 0.36. The decision engine flags this plan as **WEAKER XI**.

The original fees paid for the current squad are not in the dataset, so their amortisation and book value are left out. Sale fees are therefore treated as cash in, and profit on sale is not computed.

## 5. How to run

```bash
pip install -r requirements.txt
streamlit run app.py
```

On Windows you can also double-click `run_app.bat`. It finds Python, installs the requirements, starts the app and writes any errors to `run_log.txt`.

To run the automated tests (pipeline, model, starting XI, transfer finance and the Streamlit app):

```bash
pip install pytest
python -m pytest -q
```

To rebuild everything from the raw Kaggle file:

```bash
python extract_epl.py --input path/to/male_players.csv
python preprocess.py
python train.py
streamlit run app.py
```

## 6. Using the app

1. **Sidebar:** choose a club and formation, set the weekly wage budget, the transfer budget and amortisation terms, and adjust the decision-rule thresholds.
2. **Tab 1, Base Club Overview:** current wage bill, budget usage, overpaid players and the actual vs. fair wage scatter (points above the dashed line are paid more than the model suggests).
   It also shows squad market value, contracts ending in 2024, and the best starting XI.
3. **Tab 2, What-If Simulator:** sell players, buy players from other clubs, or change all wages by a percentage. The app shows net transfer spend, amortisation, annual cost change, a transfer ledger and the new starting XI. The status badge recommends or warns. Download the plan as a CSV.
4. **Tab 3, Sensitivity & Goal Seeking:** test how robust the results are (including by formation), and work backwards from a target budget usage to the signings that would start and fit both budgets.
5. **Tab 4, ML Model Metrics:** model accuracy, feature weights and the model comparison.

## 7. Limitations and future work

- Wages and ratings come from a video game, not real contracts, so fair wages are indicative only.
- The model ignores factors that drive real wages: international reputation, commercial value, contract length, signing bonuses and club revenue.
- Transfer fees are approximated from FC 24 market value; real fees depend on negotiation, add-ons and the selling club's situation.
- The current squad's original fees are unknown, so only new signings are amortised and profit on sale is not computed.
- The starting XI is chosen by rating within broad position groups (GK/DEF/MID/FWD); it ignores left/right footedness, specific roles and fitness.
- Possible extensions: use several FC editions to model wage growth, add real fee and amortisation data per club, and assign players to specific roles.

## 8. Repository structure

| File | Purpose |
|---|---|
| `extract_epl.py` | Builds `epl_players_fc24.csv` from the raw Kaggle file |
| `epl_players_fc24.csv` | Input data: 623 EPL players |
| `preprocess.py` | Cleaning and feature engineering |
| `train.py` | Model training, evaluation, cross-validation and scoring |
| `model_weights.json` | Saved model (scaler, coefficients, metrics) |
| `dss_logic.py` | Starting-XI and transfer-finance models (tested separately from the UI) |
| `app.py` | Streamlit decision support system |
| `tests/test_pipeline.py` | 18 automated tests (pytest) |
| `run_app.bat` | One-click launcher for Windows |
| `requirements.txt` | Python dependencies |

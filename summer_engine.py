import io
import math
import numpy as np
import pandas as pd
import requests
import streamlit as st

# Calibrated from 2021-2026 out-of-sample backtest (Net_PnL > 0)
SUMMER_AF_LEAGUES = ["ARG", "BRA", "FIN", "IRL", "JPN", "NOR", "USA"]
SUMMER_LTD_LEAGUES = ["BRA", "FIN", "JPN", "SWE"]
SUMMER_HTCS_LEAGUES = ["BRA", "FIN", "NOR", "SWE", "USA"]

ALL_SUMMER_CODES = sorted(
    set(SUMMER_AF_LEAGUES) | set(SUMMER_LTD_LEAGUES) | set(SUMMER_HTCS_LEAGUES)
)

SUMMER_NAMES = {
    "SWE": "Swedish Allsvenskan",
    "NOR": "Norwegian Eliteserien",
    "FIN": "Finnish Veikkausliiga",
    "IRL": "Irish Premier Division",
    "USA": "US Major League Soccer",
    "BRA": "Brazilian Serie A",
    "ARG": "Argentine Primera Division",
    "JPN": "Japanese J League",
}

HEADERS = {"User-Agent": "Mozilla/5.0"}
K_FACTOR = 30.0
HOME_ADV = 65.0


def _fetch_csv(session: requests.Session, url: str) -> pd.DataFrame:
    try:
        r = session.get(url, timeout=15)
        if r.status_code != 200:
            return pd.DataFrame()
        try:
            text = r.content.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = r.content.decode("cp1252", errors="replace")
        return pd.read_csv(io.StringIO(text), on_bad_lines="skip")
    except Exception:
        return pd.DataFrame()


def _odds_to_strength(oh: float, od: float, oa: float) -> float:
    if not (oh > 1.0 and od > 1.0 and oa > 1.0):
        return np.nan
    inv_sum = (1.0 / oh) + (1.0 / od) + (1.0 / oa)
    p_h = (1.0 / oh) / inv_sum
    p_d = (1.0 / od) / inv_sum
    exp_h = np.clip(p_h + 0.5 * p_d, 0.02, 0.98)
    return round(-400.0 * math.log10((1.0 / exp_h) - 1.0) - 65.0, 1)


def _get_colour(pts_list: list[int]) -> str:
    recent = pts_list[-6:]
    if len(recent) < 5:
        return "Grey"
    ave = sum(recent) / len(recent)
    if ave <= 0.8:
        return "Red"
    if ave < 2.0:
        return "Amber"
    return "Green"


def _rolling_gor(gf_list: list[int], ga_list: list[int], window: int) -> float:
    gf = gf_list[-window:]
    ga = ga_list[-window:]
    tot = sum(gf) + sum(ga)
    if len(gf) < 5 or tot == 0:
        return np.nan
    return sum(gf) / tot


@st.cache_data(ttl=21600, show_spinner=False)
def load_summer_history() -> tuple[dict, dict, dict, dict]:
    """Build Elo, 6-game form, and rolling Goal-Share Ratio (GoR) from /new/*.csv."""
    session = requests.Session()
    session.headers.update(HEADERS)
    elo, pts_hist, gf_hist, ga_hist = {}, {}, {}, {}

    for code in ALL_SUMMER_CODES:
        df = _fetch_csv(session, f"https://www.football-data.co.uk/new/{code}.csv")
        if df.empty:
            continue

        h_col = "Home" if "Home" in df.columns else "HomeTeam"
        a_col = "Away" if "Away" in df.columns else "AwayTeam"
        hg_col = "HG" if "HG" in df.columns else "FTHG"
        ag_col = "AG" if "AG" in df.columns else "FTAG"
        res_col = "Res" if "Res" in df.columns else "FTR"

        if not {h_col, a_col, hg_col, ag_col, res_col}.issubset(df.columns):
            continue

        df["Date_dt"] = pd.to_datetime(
            df["Date"], format="mixed", dayfirst=True, errors="coerce"
        )
        df[hg_col] = pd.to_numeric(df[hg_col], errors="coerce")
        df[ag_col] = pd.to_numeric(df[ag_col], errors="coerce")
        df = df.dropna(subset=["Date_dt", h_col, a_col, hg_col, ag_col]).sort_values("Date_dt")
        df = df[df["Date_dt"].dt.year >= 2018]

        for _, m in df.iterrows():
            h = str(m[h_col]).strip()
            a = str(m[a_col]).strip()
            hg = int(m[hg_col])
            ag = int(m[ag_col])
            res = str(m[res_col]).strip()
            eh = elo.get(h, 1500.0)
            ea = elo.get(a, 1500.0)

            res_h = 1.0 if res == "H" else (0.5 if res == "D" else 0.0)
            exp_h = 1.0 / (1.0 + 10.0 ** ((ea - (eh + HOME_ADV)) / 400.0))
            elo[h] = eh + K_FACTOR * (res_h - exp_h)
            elo[a] = ea + K_FACTOR * ((1.0 - res_h) - (1.0 - exp_h))

            pts_hist.setdefault(h, []).append(3 if res == "H" else (1 if res == "D" else 0))
            pts_hist.setdefault(a, []).append(3 if res == "A" else (1 if res == "D" else 0))
            gf_hist.setdefault(h, []).append(hg)
            ga_hist.setdefault(h, []).append(ag)
            gf_hist.setdefault(a, []).append(ag)
            ga_hist.setdefault(a, []).append(hg)

    return elo, pts_hist, gf_hist, ga_hist


@st.cache_data(ttl=1800, show_spinner=False)
def load_summer_fixtures() -> pd.DataFrame:
    """Pull upcoming extra-league fixtures from new_league_fixtures.csv and fixtures.csv."""
    session = requests.Session()
    session.headers.update(HEADERS)

    frames = []
    for url in (
        "https://www.football-data.co.uk/new_league_fixtures.csv",
        "https://www.football-data.co.uk/fixtures.csv",
    ):
        df = _fetch_csv(session, url)
        if not df.empty:
            frames.append(df)

    if not frames:
        return pd.DataFrame()

    fix = pd.concat(frames, ignore_index=True)

    country_to_code = {
        "Sweden": "SWE",
        "Norway": "NOR",
        "Finland": "FIN",
        "Ireland": "IRL",
        "USA": "USA",
        "Brazil": "BRA",
        "Argentina": "ARG",
        "Japan": "JPN",
    }

    def resolve_code(row) -> str:
        div = str(row.get("Div", "")).strip().upper()
        if div in ALL_SUMMER_CODES:
            return div
        country = str(row.get("Country", "")).strip()
        return country_to_code.get(country, "")

    fix["Code"] = fix.apply(resolve_code, axis=1)
    fix = fix[fix["Code"].isin(ALL_SUMMER_CODES)].copy()
    if fix.empty:
        return pd.DataFrame()

    h_col = "Home" if "Home" in fix.columns and fix["Home"].notna().any() else "HomeTeam"
    a_col = "Away" if "Away" in fix.columns and fix["Away"].notna().any() else "AwayTeam"
    fix["Home_clean"] = fix[h_col].astype(str).str.strip()
    fix["Away_clean"] = fix[a_col].astype(str).str.strip()
    fix["Date_clean"] = fix["Date"].astype(str).str.strip()

    fix = fix.drop_duplicates(subset=["Date_clean", "Home_clean", "Away_clean"]).reset_index(drop=True)
    return fix


def get_summer_qualifiers(
    af_odds_rng: tuple[float, float] = (5.0, 15.0),
    af_min_diff: float = 10.0,
    af_max_gor: float = 0.50,
    ht_odds_rng: tuple[float, float] = (2.0, 3.5),
    ltd_liability: float = 8.0,
) -> tuple[pd.DataFrame, int]:
    """Return unified DataFrame of Summer Away Fade, Summer LTD, and Summer HT CS Lay qualifiers."""
    fix = load_summer_fixtures()
    if fix.empty:
        return pd.DataFrame(), 0

    elo, pts_hist, gf_hist, ga_hist = load_summer_history()

    for side in ["H", "D", "A"]:
        prefixes = ["BFE", "BFEC", "Avg", "AvgC", "B365", "B365C", "P", "PSC"]
        cands = [f"{p}{side}" for p in prefixes if f"{p}{side}" in fix.columns]
        if cands:
            num_cols = fix[cands].apply(pd.to_numeric, errors="coerce")
            fix[f"Odd_{side}"] = num_cols.bfill(axis=1).iloc[:, 0]
        else:
            fix[f"Odd_{side}"] = np.nan

    rows = []
    for _, m in fix.iterrows():
        code = m["Code"]
        h = m["Home_clean"]
        a = m["Away_clean"]
        date_str = m["Date_clean"]
        time_str = str(m.get("Time", "")).strip()
        league_name = SUMMER_NAMES.get(code, code)
        oh, od, oa = m["Odd_H"], m["Odd_D"], m["Odd_A"]

        eh = elo.get(h, 1500.0)
        ea = elo.get(a, 1500.0)
        h_col = _get_colour(pts_hist.get(h, []))
        a_col = _get_colour(pts_hist.get(a, []))
        a_gor8 = _rolling_gor(gf_hist.get(a, []), ga_hist.get(a, []), 8)
        gor_diff10 = (
            _rolling_gor(gf_hist.get(h, []), ga_hist.get(h, []), 10)
            - _rolling_gor(gf_hist.get(a, []), ga_hist.get(a, []), 10)
        )
        s_diff = _odds_to_strength(oh, od, oa)

        base = {
            "Date": date_str,
            "Time": time_str,
            "League": league_name,
            "Source": f"SUMMER_{code}",
            "Home": h,
            "Away": a,
            "Fixture": f"{h} v {a}",
            "Home Odds": round(float(oh), 2) if pd.notna(oh) else np.nan,
            "Draw Odds": round(float(od), 2) if pd.notna(od) else np.nan,
            "Away Odds": round(float(oa), 2) if pd.notna(oa) else np.nan,
            "Strength Diff": s_diff,
            "Away SoTR": round(float(a_gor8), 3) if pd.notna(a_gor8) else np.nan,
            "H_Col": np.nan,
            "A_Col": np.nan,
            "DIY_AN": np.nan,
            "SoTR_Diff": np.nan,
            "Est_Stake": np.nan,
        }

        # 1. Summer Away Fade (reuses Away_Fade.baf)
        if (
            code in SUMMER_AF_LEAGUES
            and pd.notna(oa)
            and (af_odds_rng[0] <= oa <= af_odds_rng[1])
            and pd.notna(s_diff)
            and (s_diff >= af_min_diff)
            and pd.notna(a_gor8)
            and (a_gor8 <= af_max_gor)
        ):
            r = base.copy()
            r.update({
                "Strategy": "Away Fade",
                "Target Market": "Match Odds (Lay Away)",
                "Target Selection": a,
                "Key Odds": round(float(oa), 2),
            })
            rows.append(r)

        # 2. Summer LTD (reuses LTD.baf)
        if pd.notna(od) and od > 1.0:
            margin = eh - ea
            p_draw = 0.3270 * math.exp(-(((margin + 55.76) / 398.52) ** 2))
            diy_an = (100.0 / (1.0 / p_draw)) - (100.0 / od)
        else:
            diy_an = np.nan

        if (
            code in SUMMER_LTD_LEAGUES
            and h_col in ("Amber", "Green")
            and a_col == "Amber"
            and pd.notna(oh)
            and (oh <= 2.80)
            and pd.notna(od)
            and (3.50 < od <= 6.00)
            and pd.notna(diy_an)
            and (diy_an > -3.0)
            and pd.notna(gor_diff10)
            and (gor_diff10 >= 0.10)
        ):
            r = base.copy()
            r.update({
                "H_Col": h_col,
                "A_Col": a_col,
                "DIY_AN": round(float(diy_an), 2),
                "SoTR_Diff": round(float(gor_diff10), 3),
                "Est_Stake": round(ltd_liability / (float(od) - 1.0), 2),
                "Strategy": "LTD",
                "Target Market": "Match Odds (Lay Draw)",
                "Target Selection": "The Draw",
                "Key Odds": round(float(od), 2),
            })
            rows.append(r)

        # 3. Summer HT CS Lay (reuses HTCS_Lay.baf)
        if (
            code in SUMMER_HTCS_LEAGUES
            and pd.notna(oh)
            and (ht_odds_rng[0] <= oh <= ht_odds_rng[1])
        ):
            r = base.copy()
            r.update({
                "Strategy": "MAIN HT CS Lay",
                "Target Market": "Correct Score (Lay HT Score)",
                "Target Selection": "Current Score at HT",
                "Key Odds": round(float(oh), 2),
            })
            rows.append(r)

    if not rows:
        return pd.DataFrame(), len(fix)

    out = pd.DataFrame(rows)
    out["_sort_dt"] = pd.to_datetime(
        out["Date"] + " " + out["Time"].replace("", "00:00"),
        dayfirst=True,
        errors="coerce",
    )
    out = out.sort_values(["_sort_dt", "League", "Fixture"]).drop(columns=["_sort_dt"]).reset_index(drop=True)
    return out, len(fix)

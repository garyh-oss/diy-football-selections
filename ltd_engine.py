import io
import math
import numpy as np
import pandas as pd
import requests
import streamlit as st

HISTORICAL_SEASONS = ["1819", "1920", "2021", "2122", "2223", "2324", "2425", "2526"]
CURRENT_SEASON = "2627"
LTD_LEAGUES = ["E0", "E1", "SC0", "D1", "I1", "SP1", "F1", "N1", "B1", "P1", "T1"]

K_FACTOR = 30.0
HOME_ADV = 65.0
HEADERS = {"User-Agent": "Mozilla/5.0"}
KEEP_COLS = [
    "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR",
    "HST", "AST", "BFEH", "BFED", "BFEA",
    "AvgH", "AvgD", "AvgA", "B365H", "B365D", "B365A",
]


def _fetch_csv(session: requests.Session, url: str) -> pd.DataFrame:
    r = session.get(url, timeout=15)
    if r.status_code != 200:
        return pd.DataFrame()
    try:
        text = r.content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = r.content.decode("cp1252", errors="replace")
    return pd.read_csv(io.StringIO(text), on_bad_lines="skip")


def _load_seasons(seasons: list[str]) -> pd.DataFrame:
    session = requests.Session()
    session.headers.update(HEADERS)
    frames = []
    for s in seasons:
        for lg in LTD_LEAGUES:
            df = _fetch_csv(session, f"https://www.football-data.co.uk/mmz4281/{s}/{lg}.csv")
            if df.empty:
                continue
            cols = [c for c in KEEP_COLS if c in df.columns]
            sub = df[cols].copy()
            sub["Season"] = s
            sub["Div"] = lg
            frames.append(sub)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).copy()


@st.cache_data(ttl=86400, show_spinner=False)
def load_historical_base() -> pd.DataFrame:
    """Cached for 24h — completed seasons never change."""
    return _load_seasons(HISTORICAL_SEASONS)


@st.cache_data(ttl=1800, show_spinner=False)
def load_current_season_and_fixtures() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cached for 30m — cleared when you hit Refresh Live Feed."""
    curr = _load_seasons([CURRENT_SEASON])
    session = requests.Session()
    session.headers.update(HEADERS)
    fix = _fetch_csv(session, "https://www.football-data.co.uk/fixtures.csv")
    return curr, fix


def _get_colour(pts_list: list[int]) -> str:
    recent = pts_list[-6:]
    if not recent:
        return "Grey"
    ave = sum(recent) / len(recent)
    if ave <= 0.8:
        return "Red"
    if ave < 2.0:
        return "Amber"
    return "Green"


def build_team_state() -> tuple[dict, dict, dict, pd.DataFrame]:
    hist = load_historical_base()
    curr, fixtures = load_current_season_and_fixtures()
    raw = pd.concat([hist, curr], ignore_index=True).copy()

    raw["Date_dt"] = pd.to_datetime(raw["Date"], format="mixed", dayfirst=True, errors="coerce")
    for col in ["FTHG", "FTAG", "HST", "AST"]:
        if col in raw.columns:
            raw[col] = pd.to_numeric(raw[col], errors="coerce")

    raw = (
        raw.dropna(subset=["Date_dt", "HomeTeam", "AwayTeam", "FTHG", "FTAG"])
        .sort_values("Date_dt")
        .reset_index(drop=True)
    )

    elo, pts_hist, sotr_hist = {}, {}, {}

    for _, m in raw.iterrows():
        h, a = str(m["HomeTeam"]).strip(), str(m["AwayTeam"]).strip()
        eh, ea = elo.get(h, 1500.0), elo.get(a, 1500.0)

        res_h = 1.0 if m["FTR"] == "H" else (0.5 if m["FTR"] == "D" else 0.0)
        exp_h = 1.0 / (1.0 + 10.0 ** ((ea - (eh + HOME_ADV)) / 400.0))
        elo[h] = eh + K_FACTOR * (res_h - exp_h)
        elo[a] = ea + K_FACTOR * ((1.0 - res_h) - (1.0 - exp_h))

        pts_h = 3 if m["FTR"] == "H" else (1 if m["FTR"] == "D" else 0)
        pts_a = 3 if m["FTR"] == "A" else (1 if m["FTR"] == "D" else 0)
        pts_hist.setdefault(h, []).append(pts_h)
        pts_hist.setdefault(a, []).append(pts_a)

        if pd.notna(m.get("HST")) and pd.notna(m.get("AST")) and (m["HST"] + m["AST"]) > 0:
            tot = m["HST"] + m["AST"]
            sotr_hist.setdefault(h, []).append(m["HST"] / tot)
            sotr_hist.setdefault(a, []).append(m["AST"] / tot)

    return elo, pts_hist, sotr_hist, fixtures


def get_ltd_qualifiers(liability: float = 8.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns:
      1. display_df: Full metric breakdown for the Streamlit UI
      2. ba_df: Bet Angel Guardian-ready export rows
    """
    elo, pts_hist, sotr_hist, fix = build_team_state()
    if fix.empty or "Div" not in fix.columns:
        return pd.DataFrame(), pd.DataFrame()

    fix = fix[fix["Div"].isin(LTD_LEAGUES)].copy()
    if fix.empty:
        return pd.DataFrame(), pd.DataFrame()

    for side in ["H", "D", "A"]:
        cols = [c for c in [f"BFE{side}", f"Avg{side}", f"B365{side}"] if c in fix.columns]
        if cols:
            fix[f"Odd_{side}"] = pd.to_numeric(fix[cols].bfill(axis=1).iloc[:, 0], errors="coerce")
        else:
            fix[f"Odd_{side}"] = np.nan

    rows = []
    for _, m in fix.iterrows():
        h, a = str(m["HomeTeam"]).strip(), str(m["AwayTeam"]).strip()
        eh, ea = elo.get(h, 1500.0), elo.get(a, 1500.0)
        h_col = _get_colour(pts_hist.get(h, []))
        a_col = _get_colour(pts_hist.get(a, []))

        h_sotr = float(np.mean(sotr_hist[h][-10:])) if len(sotr_hist.get(h, [])) >= 5 else np.nan
        a_sotr = float(np.mean(sotr_hist[a][-10:])) if len(sotr_hist.get(a, [])) >= 5 else np.nan
        sotr_diff = h_sotr - a_sotr

        oh, od = m["Odd_H"], m["Odd_D"]
        if pd.notna(od) and od > 1.0:
            margin = eh - ea
            p_draw = 0.3270 * math.exp(-(((margin + 55.76) / 398.52) ** 2))
            elo_do = 1.0 / p_draw
            diy_an = (100.0 / elo_do) - (100.0 / od)
        else:
            diy_an = np.nan

        if (
            h_col in ("Amber", "Green")
            and a_col == "Amber"
            and pd.notna(oh) and oh <= 2.80
            and pd.notna(od) and (3.50 < od <= 6.00)
            and pd.notna(diy_an) and diy_an > -3.0
            and pd.notna(sotr_diff) and sotr_diff >= 0.10
        ):
            rows.append({
                "Date": m.get("Date", ""),
                "Time": m.get("Time", ""),
                "Div": m["Div"],
                "Home": h,
                "Away": a,
                "H_Col": h_col,
                "A_Col": a_col,
                "Odd_H": round(float(oh), 2),
                "Odd_D": round(float(od), 2),
                "DIY_AN": round(float(diy_an), 2),
                "SoTR_Diff": round(float(sotr_diff), 3),
                "Est_Stake": round(liability / (float(od) - 1.0), 2),
            })

    if not rows:
        return pd.DataFrame(), pd.DataFrame()

    display_df = pd.DataFrame(rows).sort_values(["Date", "Time"]).reset_index(drop=True)
    ba_df = pd.DataFrame({
        "Date": display_df["Date"],
        "Time": display_df["Time"],
        "Event": display_df["Home"] + " v " + display_df["Away"],
        "Market": "Match Odds",
        "Selection": "The Draw",
        "Strategy": "LTD",
        "Reference Odds": display_df["Odd_D"],
    })
    return display_df, ba_df

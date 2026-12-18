import io
import math
import re
from datetime import datetime
import numpy as np
import pandas as pd
import requests
import streamlit as st
from ltd_engine import get_ltd_qualifiers, load_current_season_and_fixtures
from summer_engine import (
    SUMMER_AF_LEAGUES,
    SUMMER_HTCS_LEAGUES,
    SUMMER_LTD_LEAGUES,
    get_summer_qualifiers,
    load_summer_fixtures,
    load_summer_history,
)

st.set_page_config(
    page_title="DIY Football Selections",
    page_icon="🎯",
    layout="wide",
)

HEADERS = {"User-Agent": "Mozilla/5.0"}

# Amended Winter MAIN bucket (Bundesliga + Premier League only)
DEFAULT_MAIN_DIVS = ["E0", "D1"]
DEFAULT_ALT_DIVS = [
    "E2", "E3", "EC", "SC0", "SC1",
    "D2", "I2", "SP2", "F2",
    "N1", "B1", "P1", "T1", "G1",
]

DIV_NAMES = {
    "E0": "English Premier League",
    "E1": "English Championship",
    "E2": "English League One",
    "E3": "English League Two",
    "EC": "English National League",
    "SC0": "Scottish Premiership",
    "SC1": "Scottish Championship",
    "D1": "German Bundesliga",
    "D2": "German Bundesliga 2",
    "I1": "Italian Serie A",
    "I2": "Italian Serie B",
    "SP1": "Spanish La Liga",
    "SP2": "Spanish Segunda",
    "F1": "French Ligue 1",
    "F2": "French Ligue 2",
    "N1": "Dutch Eredivisie",
    "B1": "Belgian Pro League",
    "P1": "Portuguese Primeira Liga",
    "T1": "Turkish Super Lig",
    "G1": "Greek Super League",
}

TEAM_DISPLAY_MAP = {
    "Buyuksehyr": "Basaksehir",
    # Add any other legacy football-data.co.uk aliases here as you spot them:
    # "Ein Frankfurt": "Eintracht Frankfurt",
    # "Nott'm Forest": "Nottingham Forest",
}


def map_display_name(name: str) -> str:
    clean = str(name).strip()
    return TEAM_DISPLAY_MAP.get(clean, clean)


# ==============================================================================
# 0. +50% STEP-COMPOUNDING BANKROLL CALCULATOR
# ==============================================================================
def calculate_step_staking(
    current_bank: float,
    start_bank: float = 400.0,
    base_liab: float = 8.0,
    liab_cap: float = 200.0,
) -> tuple[int, float, float, float]:
    """Return (tier, active_liability, next_step_up_bank, step_down_bank)."""
    if current_bank < start_bank or start_bank <= 0:
        tier = 0
    else:
        tier = int(
            math.floor(math.log(current_bank / start_bank) / math.log(1.5) + 1e-9)
        )
    active_liab = round(min(base_liab * (1.5 ** tier), liab_cap), 2)
    next_up = round(start_bank * (1.5 ** (tier + 1)), 2)
    step_down = round(start_bank * (1.5 ** tier), 2) if tier > 0 else 0.0
    return tier, active_liab, next_up, step_down


# ==============================================================================
# 1. LIVE DATA FETCHERS & METRIC BUILDERS
# ==============================================================================
def odds_to_strength(h_odds, d_odds, a_odds):
    """Convert 1X2 decimal odds into implied Home - Away strength margin."""
    try:
        h, d, a = float(h_odds), float(d_odds), float(a_odds)
        if not (h > 1.0 and d > 1.0 and a > 1.0):
            return np.nan
        inv_sum = (1.0 / h) + (1.0 / d) + (1.0 / a)
        p_h = (1.0 / h) / inv_sum
        p_d = (1.0 / d) / inv_sum
        exp_h = np.clip(p_h + 0.5 * p_d, 0.02, 0.98)
        return round(-400.0 * math.log10((1.0 / exp_h) - 1.0) - 65.0, 1)
    except Exception:
        return np.nan


@st.cache_data(ttl=1800)
def fetch_live_fixtures_and_stats(main_divs, alt_divs):
    r_fix = requests.get(
        "https://www.football-data.co.uk/fixtures.csv", headers=HEADERS, timeout=12
    )
    r_fix.raise_for_status()
    fdf = pd.read_csv(
        io.BytesIO(r_fix.content), encoding="utf-8-sig", on_bad_lines="skip"
    )

    tracked_divs = set(main_divs) | set(alt_divs)
    fdf = fdf[fdf["Div"].isin(tracked_divs)].copy()
    if fdf.empty:
        return pd.DataFrame()

    # Fetch current-season results to calculate rolling Shots on Target Ratio (SoTR)
    sotr_lookup = {}
    for div in sorted(fdf["Div"].dropna().unique()):
        for season_code in ("2627", "2526"):
            url = f"https://www.football-data.co.uk/mmz4281/{season_code}/{div}.csv"
            try:
                rs = requests.get(url, headers=HEADERS, timeout=8)
                if rs.status_code == 200 and "HomeTeam" in rs.text:
                    sdf = pd.read_csv(
                        io.BytesIO(rs.content),
                        encoding="utf-8-sig",
                        on_bad_lines="skip",
                    )
                    if {"HomeTeam", "AwayTeam", "HST", "AST"}.issubset(sdf.columns):
                        sdf["HST"] = pd.to_numeric(sdf["HST"], errors="coerce")
                        sdf["AST"] = pd.to_numeric(sdf["AST"], errors="coerce")
                        sdf = sdf.dropna(subset=["HST", "AST"])
                        teams = set(sdf["HomeTeam"].dropna()) | set(
                            sdf["AwayTeam"].dropna()
                        )
                        for t in teams:
                            th = sdf[sdf["HomeTeam"] == t].tail(8)
                            ta = sdf[sdf["AwayTeam"] == t].tail(8)
                            sot_for = th["HST"].sum() + ta["AST"].sum()
                            sot_ag = th["AST"].sum() + ta["HST"].sum()
                            if (sot_for + sot_ag) > 0:
                                sotr_lookup[(div, str(t).strip())] = round(
                                    sot_for / (sot_for + sot_ag), 3
                                )
                    break
            except Exception:
                continue

    rows = []
    for _, row in fdf.iterrows():
        div = str(row.get("Div", "")).strip()
        h = str(row.get("HomeTeam", "")).strip()
        a = str(row.get("AwayTeam", "")).strip()
        oh = pd.to_numeric(
            row.get("AvgH") if pd.notna(row.get("AvgH")) else row.get("B365H"),
            errors="coerce",
        )
        od = pd.to_numeric(
            row.get("AvgD") if pd.notna(row.get("AvgD")) else row.get("B365D"),
            errors="coerce",
        )
        oa = pd.to_numeric(
            row.get("AvgA") if pd.notna(row.get("AvgA")) else row.get("B365A"),
            errors="coerce",
        )

        source = "MAIN" if div in main_divs else "ALTERNATE"
        diff = odds_to_strength(oh, od, oa)
        a_sotr = sotr_lookup.get((div, a), np.nan)
        h_sotr = sotr_lookup.get((div, h), np.nan)

        rows.append({
            "Date": str(row.get("Date", "")).strip(),
            "Time": str(row.get("Time", "")).strip(),
            "Div": div,
            "League": DIV_NAMES.get(div, div),
            "Source": source,
            "Home": h,
            "Away": a,
            "Fixture": f"{h} v {a}",
            "Home Odds": round(float(oh), 2) if pd.notna(oh) else np.nan,
            "Draw Odds": round(float(od), 2) if pd.notna(od) else np.nan,
            "Away Odds": round(float(oa), 2) if pd.notna(oa) else np.nan,
            "Strength Diff": diff,
            "Home SoTR": h_sotr,
            "Away SoTR": a_sotr,
        })

    out = pd.DataFrame(rows)
    out["_sort_dt"] = pd.to_datetime(
        out["Date"] + " " + out["Time"].replace("", "00:00"),
        dayfirst=True,
        errors="coerce",
    )
    return (
        out.sort_values(["_sort_dt", "League", "Fixture"])
        .drop(columns=["_sort_dt"])
        .reset_index(drop=True)
    )


# ==============================================================================
# 2. FILE / GOOGLE DRIVE LOADER (SUPPORTS DIY LEDGER & UPLOADED XLSX)
# ==============================================================================
def normalize_gdrive_url(url):
    url = url.strip()
    m_sheet = re.search(r"/spreadsheets/d/([a-zA-Z0-9-_]+)", url)
    if m_sheet:
        return (
            f"https://docs.google.com/spreadsheets/d/{m_sheet.group(1)}/export?format=xlsx"
        )
    m_file = re.search(r"/file/d/([a-zA-Z0-9-_]+)", url)
    if m_file:
        return f"https://drive.google.com/uc?export=download&id={m_file.group(1)}"
    return url


def parse_uploaded_workbook(file_bytes, filename):
    if filename.lower().endswith(".csv"):
        df = pd.read_csv(io.BytesIO(file_bytes))
        return "DIY", df

    xls = pd.ExcelFile(io.BytesIO(file_bytes))
    sheet = "Sheet1" if "Sheet1" in xls.sheet_names else xls.sheet_names[0]
    df = pd.read_excel(xls, sheet_name=sheet)

    cols_lower = {str(c).strip().lower() for c in df.columns}
    if df.shape[1] >= 40 and ("home8" in cols_lower or "draw20" in cols_lower):
        return "WIDE_WB", df
    return "DIY", df


# ==============================================================================
# 3. STRATEGY FILTER ENGINES
# ==============================================================================
def run_diy_filters(
    df, af_min_odds, af_max_odds, af_min_diff, af_max_sotr, ht_min_odds, ht_max_odds
):
    work = df.copy()
    col_map = {str(c).strip().lower(): c for c in work.columns}

    def pick_col(candidates):
        for cand in candidates:
            if cand.lower() in col_map:
                return col_map[cand.lower()]
        return None

    c_src = pick_col(["Source", "Feed"])
    c_ho = pick_col(["Home Odds", "AvgH", "B365H", "Home"])
    c_do = pick_col(["Draw Odds", "AvgD", "B365D", "Draw"])
    c_ao = pick_col(["Away Odds", "AvgA", "B365A", "Away"])
    c_diff = pick_col(["Strength Diff", "Elo Diff", "Away Diff"])
    c_sotr = pick_col(["Away SoTR", "Away_SoTR", "SoTR_A"])
    c_date = pick_col(["Date", "Match Date"])
    c_time = pick_col(["Time", "KO"])
    c_lg = pick_col(["League", "Div", "Competition"])
    c_h = pick_col(["Home", "HomeTeam", "Home Team"])
    c_a = pick_col(["Away", "AwayTeam", "Away Team"])
    c_res = pick_col(["Result", "FTR", "FT Score", "Score"])

    if c_res:
        work = work[
            work[c_res].isna()
            | (work[c_res].astype(str).str.strip().isin(["", "nan", "None"]))
        ].copy()

    std = pd.DataFrame({
        "Date": work[c_date].astype(str) if c_date else "",
        "Time": work[c_time].astype(str) if c_time else "",
        "League": work[c_lg].astype(str) if c_lg else "",
        "Source": work[c_src].astype(str).str.strip().str.upper() if c_src else "MAIN",
        "Home": work[c_h].astype(str).str.strip() if c_h else "",
        "Away": work[c_a].astype(str).str.strip() if c_a else "",
        "Home Odds": pd.to_numeric(work[c_ho], errors="coerce") if c_ho else np.nan,
        "Draw Odds": pd.to_numeric(work[c_do], errors="coerce") if c_do else np.nan,
        "Away Odds": pd.to_numeric(work[c_ao], errors="coerce") if c_ao else np.nan,
        "Strength Diff": pd.to_numeric(work[c_diff], errors="coerce") if c_diff else np.nan,
        "Away SoTR": pd.to_numeric(work[c_sotr], errors="coerce") if c_sotr else np.nan,
    })
    std["Fixture"] = std["Home"] + " v " + std["Away"]

    af_mask = (
        (std["Source"] == "ALTERNATE")
        & (std["Away Odds"] >= af_min_odds)
        & (std["Away Odds"] <= af_max_odds)
        & (std["Strength Diff"] >= af_min_diff)
        & (std["Away SoTR"] <= af_max_sotr)
    )
    af_df = std[af_mask].copy()
    af_df["Strategy"] = "Away Fade"
    af_df["Target Market"] = "Match Odds (Lay Away)"
    af_df["Target Selection"] = af_df["Away"]
    af_df["Key Odds"] = af_df["Away Odds"]

    ht_mask = (
        (std["Source"] == "MAIN")
        & (std["Home Odds"] >= ht_min_odds)
        & (std["Home Odds"] <= ht_max_odds)
    )
    ht_df = std[ht_mask].copy()
    ht_df["Strategy"] = "MAIN HT CS Lay"
    ht_df["Target Market"] = "Correct Score (Lay HT Score)"
    ht_df["Target Selection"] = "Current Score at HT"
    ht_df["Key Odds"] = ht_df["Home Odds"]

    combined = pd.concat([af_df, ht_df], ignore_index=True)
    return combined, len(std)


def format_live_ltd_rows(ltd_display, raw_df):
    """Map ltd_engine output into the unified selections DataFrame schema."""
    if ltd_display.empty:
        return pd.DataFrame()

    away_odds_map = {}
    if not raw_df.empty and {"Home", "Away", "Away Odds"}.issubset(raw_df.columns):
        for _, r in raw_df.iterrows():
            away_odds_map[(str(r["Home"]).strip(), str(r["Away"]).strip())] = r[
                "Away Odds"
            ]

    return pd.DataFrame({
        "Date": ltd_display["Date"].astype(str).str.strip(),
        "Time": ltd_display["Time"].astype(str).str.strip(),
        "League": ltd_display["Div"].map(
            lambda d: DIV_NAMES.get(str(d).strip(), str(d).strip())
        ),
        "Source": "LTD_11",
        "Home": ltd_display["Home"].astype(str).str.strip(),
        "Away": ltd_display["Away"].astype(str).str.strip(),
        "Fixture": (
            ltd_display["Home"].astype(str).str.strip()
            + " v "
            + ltd_display["Away"].astype(str).str.strip()
        ),
        "Home Odds": pd.to_numeric(ltd_display["Odd_H"], errors="coerce"),
        "Draw Odds": pd.to_numeric(ltd_display["Odd_D"], errors="coerce"),
        "Away Odds": [
            away_odds_map.get((str(h).strip(), str(a).strip()), np.nan)
            for h, a in zip(ltd_display["Home"], ltd_display["Away"])
        ],
        "Strength Diff": np.nan,
        "Away SoTR": np.nan,
        "H_Col": ltd_display["H_Col"],
        "A_Col": ltd_display["A_Col"],
        "DIY_AN": pd.to_numeric(ltd_display["DIY_AN"], errors="coerce"),
        "SoTR_Diff": pd.to_numeric(ltd_display["SoTR_Diff"], errors="coerce"),
        "Est_Stake": pd.to_numeric(ltd_display["Est_Stake"], errors="coerce"),
        "Strategy": "LTD",
        "Target Market": "Match Odds (Lay Draw)",
        "Target Selection": "The Draw",
        "Key Odds": pd.to_numeric(ltd_display["Odd_D"], errors="coerce"),
    })


def run_wide_wb_filters(df):
    """Apply LTD filter on an uploaded wide-format workbook .xlsx."""
    unplayed = df[
        df.iloc[:, 43].isna() | (df.iloc[:, 43].astype(str).str.strip() == "")
    ].copy()
    lg = unplayed.iloc[:, 4].astype(str).str.strip()
    t_col = unplayed.iloc[:, 19].astype(str).str.strip()
    u_col = unplayed.iloc[:, 20].astype(str).str.strip()
    v_num = pd.to_numeric(unplayed.iloc[:, 21], errors="coerce")
    w_num = pd.to_numeric(unplayed.iloc[:, 22], errors="coerce")
    x_num = pd.to_numeric(unplayed.iloc[:, 23], errors="coerce")
    ai_num = pd.to_numeric(unplayed.iloc[:, 34], errors="coerce")
    an_num = pd.to_numeric(unplayed.iloc[:, 39], errors="coerce")

    base = pd.DataFrame({
        "Date": unplayed.iloc[:, 2].astype(str).str.strip(),
        "Time": unplayed.iloc[:, 3].astype(str).str.strip(),
        "League": lg,
        "Home": unplayed.iloc[:, 5].astype(str).str.strip(),
        "Away": unplayed.iloc[:, 6].astype(str).str.strip(),
        "Home Odds": v_num,
        "Draw Odds": w_num,
        "Away Odds": x_num,
        "Strength Diff": ai_num,
        "Away SoTR": np.nan,
    })
    base["Fixture"] = base["Home"] + " v " + base["Away"]

    ltd_mask = (
        lg.isin(["English Championship", "English Premier League", "French Ligue 1"])
        & t_col.isin(["Amber", "Green"])
        & (u_col == "Amber")
        & (v_num <= 2.8)
        & (an_num > -3)
    )
    ltd_df = base[ltd_mask].copy()
    ltd_df["Strategy"] = "LTD"
    ltd_df["Target Market"] = "Match Odds (Lay Draw)"
    ltd_df["Target Selection"] = "The Draw"
    ltd_df["Key Odds"] = ltd_df["Draw Odds"]

    return ltd_df, len(unplayed)


def fmt_odd(val):
    return f"{float(val):.2f}" if pd.notna(val) else "-"


@st.cache_data
def to_csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8")


# ==============================================================================
# 4. UI LAYOUT & CONTROLS
# ==============================================================================
hdr1, hdr2 = st.columns([4, 1])
with hdr1:
    st.title("🎯 DIY Football Selections")
    st.caption("Automated strategy shortlists, +50% step-compounding & CSV exports")
with hdr2:
    st.write("")
    if st.button("🔄 Refresh Live Feed", use_container_width=True):
        fetch_live_fixtures_and_stats.clear()
        load_current_season_and_fixtures.clear()
        load_summer_fixtures.clear()
        load_summer_history.clear()
        st.rerun()

ctrl1, ctrl2 = st.columns([3, 2])
with ctrl1:
    data_mode = st.radio(
        "Data Source",
        options=[
            "Live Auto-Fetch (football-data.co.uk)",
            "Upload File (.csv / .xlsx) or Google Drive Link",
        ],
        horizontal=True,
    )
with ctrl2:
    season_mode = st.radio(
        "Season Calendar",
        options=["Winter (Sep–May)", "Summer (Apr–Oct)", "All Active"],
        horizontal=True,
    )

with st.expander("Bankroll & +50% Step-Compounding Manager", expanded=False):
    b1, b2, b3, b4 = st.columns(4)
    with b1:
        start_bank = st.number_input(
            "Starting Bank (£)", value=400.0, min_value=50.0, step=50.0
        )
    with b2:
        current_bank = st.number_input(
            "Current Betfair Bank (£)", value=431.0, min_value=10.0, step=10.0
        )
    with b3:
        base_liab = st.number_input(
            "Base Liability (£)", value=8.0, min_value=1.0, step=1.0
        )
    with b4:
        liab_cap = st.number_input(
            "Max Liability Cap (£)", value=200.0, min_value=10.0, step=10.0
        )

    step_tier, active_liability, next_step_bank, step_down_bank = calculate_step_staking(
        current_bank=current_bank,
        start_bank=start_bank,
        base_liab=base_liab,
        liab_cap=liab_cap,
    )
    step_down_txt = f"£{step_down_bank:,.2f}" if step_down_bank > 0 else "None (Tier 0)"
    st.info(
        f"**Tier {step_tier}** | Active Guardian Liability: **£{active_liability:,.2f}** "
        f"| Next +50% Step-Up at: **£{next_step_bank:,.2f}** | Step-Down Floor: **{step_down_txt}**"
    )

with st.expander("Strategy Rules & League Buckets", expanded=False):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Away Fade (`ALTERNATE` / Summer GoR)**")
        af_odds_rng = st.slider("Away Odds Range", 2.0, 25.0, (5.0, 15.0), 0.5)
        af_min_diff = st.number_input("Min Strength / Elo Diff", value=10.0, step=1.0)
        af_max_sotr = st.number_input(
            "Max Away SoTR / GoR", value=0.50, min_value=0.0, max_value=1.0, step=0.05
        )
        st.caption(f"Calibrated Summer AF: {', '.join(SUMMER_AF_LEAGUES)}")
    with c2:
        st.markdown("**MAIN HT CS Lay (`MAIN` / Summer)**")
        ht_odds_rng = st.slider("Home Odds Range", 1.2, 6.0, (2.0, 3.5), 0.1)
        main_divs = st.multiselect(
            "Winter MAIN Leagues", options=list(DIV_NAMES.keys()), default=DEFAULT_MAIN_DIVS
        )
        alt_divs = st.multiselect(
            "Winter ALTERNATE Leagues",
            options=list(DIV_NAMES.keys()),
            default=DEFAULT_ALT_DIVS,
        )
        st.caption(f"Calibrated Summer HTCS: {', '.join(SUMMER_HTCS_LEAGUES)}")
    with c3:
        st.markdown("**Lay the Draw — LTD**")
        enable_ltd = st.checkbox("Include Live LTD Qualifiers", value=True)
        st.caption(
            f"Uses Active Liability (£{active_liability:,.2f}). "
            f"Winter: SoTR Diff >= 0.10 | Summer ({', '.join(SUMMER_LTD_LEAGUES)}): GoR Diff >= 0.10"
        )

selections_df = pd.DataFrame()
total_scanned = 0

if data_mode == "Live Auto-Fetch (football-data.co.uk)":
    parts = []
    raw_df = pd.DataFrame()

    if season_mode in ("Winter (Sep–May)", "All Active"):
        with st.spinner("Pulling winter fixtures & rolling SoTR stats..."):
            raw_df = fetch_live_fixtures_and_stats(main_divs, alt_divs)

        if not raw_df.empty:
            w_df, w_scanned = run_diy_filters(
                raw_df,
                af_odds_rng[0],
                af_odds_rng[1],
                af_min_diff,
                af_max_sotr,
                ht_odds_rng[0],
                ht_odds_rng[1],
            )
            total_scanned += w_scanned
            if not w_df.empty:
                parts.append(w_df)

        if enable_ltd:
            with st.spinner("Calculating 9-season Elo & SoTR state for LTD..."):
                ltd_display, _ = get_ltd_qualifiers(liability=active_liability)
            ltd_rows = format_live_ltd_rows(ltd_display, raw_df)
            if not ltd_rows.empty:
                parts.append(ltd_rows)

    if season_mode in ("Summer (Apr–Oct)", "All Active"):
        with st.spinner("Pulling summer fixtures & Goal-Share state..."):
            s_df, s_scanned = get_summer_qualifiers(
                af_odds_rng=af_odds_rng,
                af_min_diff=af_min_diff,
                af_max_gor=af_max_sotr,
                ht_odds_rng=ht_odds_rng,
                ltd_liability=active_liability,
            )
            total_scanned += s_scanned
            if not s_df.empty:
                if not enable_ltd:
                    s_df = s_df[s_df["Strategy"] != "LTD"]
                if not s_df.empty:
                    parts.append(s_df)

    if parts:
        selections_df = pd.concat(parts, ignore_index=True)

    if total_scanned == 0 and selections_df.empty:
        st.warning("No upcoming fixtures returned for the selected season calendar right now.")
        st.stop()
else:
    u1, u2 = st.columns(2)
    with u1:
        uploaded = st.file_uploader("Upload DIY Ledger or Workbook", type=["csv", "xlsx"])
    with u2:
        gdrive_url = st.text_input("Or paste Google Drive / Google Sheets share link")

    file_bytes, fname = None, None
    if uploaded is not None:
        file_bytes, fname = uploaded.read(), uploaded.name
    elif gdrive_url.strip():
        try:
            dl_url = normalize_gdrive_url(gdrive_url)
            resp = requests.get(dl_url, headers=HEADERS, timeout=15)
            resp.raise_for_status()
            file_bytes, fname = resp.content, "drive_sheet.xlsx"
        except Exception as e:
            st.error(
                f"Could not download from Drive link (make sure link sharing is set to 'Anyone with the link'): {e}"
            )

    if file_bytes is None:
        st.info(
            "Upload your `.csv` / `.xlsx` file or paste a Google Drive link above to generate your selections."
        )
        st.stop()

    schema_type, parsed_df = parse_uploaded_workbook(file_bytes, fname)
    if schema_type == "WIDE_WB":
        selections_df, total_scanned = run_wide_wb_filters(parsed_df)
    else:
        selections_df, total_scanned = run_diy_filters(
            parsed_df,
            af_odds_rng[0],
            af_odds_rng[1],
            af_min_diff,
            af_max_sotr,
            ht_odds_rng[0],
            ht_odds_rng[1],
        )

# ==============================================================================
# 5. DISPLAY SELECTIONS & CSV DOWNLOAD BUTTONS
# ==============================================================================
st.divider()

strategies_found = (
    selections_df["Strategy"].unique().tolist() if not selections_df.empty else []
)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Upcoming Matches Scanned", f"{total_scanned:,}")
k2.metric("Total Qualifiers", f"{len(selections_df):,}")
k3.metric("Active Liability", f"£{active_liability:,.2f}")
k4.metric("Next +50% Trigger", f"£{next_step_bank:,.2f}")

if selections_df.empty:
    st.info("Zero fixtures qualified under the current rules.")
    st.stop()

strat_filter = st.multiselect(
    "Show Strategies",
    options=strategies_found,
    default=strategies_found,
)
view_df = selections_df[selections_df["Strategy"].isin(strat_filter)].copy()
view_df["Home"] = view_df["Home"].map(map_display_name)
view_df["Away"] = view_df["Away"].map(map_display_name)
view_df["Fixture"] = view_df["Home"] + " v " + view_df["Away"]
view_df["Target Selection"] = view_df["Target Selection"].map(map_display_name)

export_cols = [
    c
    for c in [
        "Date",
        "Time",
        "League",
        "Strategy",
        "Fixture",
        "Home Odds",
        "Draw Odds",
        "Away Odds",
        "Strength Diff",
        "Away SoTR",
        "H_Col",
        "A_Col",
        "DIY_AN",
        "SoTR_Diff",
        "Est_Stake",
    ]
    if c in view_df.columns
]
clean_export = view_df[export_cols].copy()

guardian_export = pd.DataFrame({
    "Date": view_df["Date"],
    "Time": view_df["Time"],
    "Event": view_df["Fixture"],
    "Market": view_df["Target Market"],
    "Selection": view_df["Target Selection"],
    "Strategy": view_df["Strategy"],
    "Reference Odds": view_df["Key Odds"],
    "Target Liability": active_liability,
})

today_tag = datetime.now().strftime("%Y-%m-%d")
dl1, dl2 = st.columns(2)
with dl1:
    st.download_button(
        label="⬇️ Download Selections CSV",
        data=to_csv_bytes(clean_export),
        file_name=f"diy_selections_{today_tag}.csv",
        mime="text/csv",
        type="primary",
        use_container_width=True,
    )
with dl2:
    st.download_button(
        label="⬇️ Download BetAngel Guardian CSV",
        data=to_csv_bytes(guardian_export),
        file_name=f"guardian_shortlist_{today_tag}.csv",
        mime="text/csv",
        use_container_width=True,
    )

BADGE_COLORS = {
    "Away Fade": "#10b981",
    "MAIN HT CS Lay": "#3b82f6",
    "LTD": "#f59e0b",
}

for strat in strat_filter:
    sub = view_df[view_df["Strategy"] == strat]
    st.subheader(f"📌 {strat} ({len(sub)})")
    for _, r in sub.iterrows():
        badge_color = BADGE_COLORS.get(strat, "#6b7280")
        is_summer = str(r.get("Source", "")).startswith("SUMMER_")
        ratio_lbl = "Away GoR" if is_summer else "Away SoTR"
        diff_lbl = "GoR Diff" if is_summer else "SoTR Diff"

        extra_bits = []
        if pd.notna(r.get("Strength Diff")):
            extra_bits.append(f"Diff: <b>{r['Strength Diff']:+.1f}</b>")
        if pd.notna(r.get("Away SoTR")):
            extra_bits.append(f"{ratio_lbl}: <b>{r['Away SoTR']:.2f}</b>")
        if pd.notna(r.get("H_Col")) and pd.notna(r.get("A_Col")):
            extra_bits.append(f"Form: <b>{r['H_Col']}</b> v <b>{r['A_Col']}</b>")
        if pd.notna(r.get("DIY_AN")):
            extra_bits.append(f"DIY_AN: <b>{r['DIY_AN']:+.2f}</b>")
        if pd.notna(r.get("SoTR_Diff")):
            extra_bits.append(f"{diff_lbl}: <b>{r['SoTR_Diff']:+.3f}</b>")
        if pd.notna(r.get("Est_Stake")):
            extra_bits.append(f"Est Stake: <b>£{r['Est_Stake']:.2f}</b>")

        extra_txt = (
            (" &nbsp;·&nbsp; " + " &nbsp;·&nbsp; ".join(extra_bits)) if extra_bits else ""
        )
        st.markdown(
            f"""
            <div style="border-left: 4px solid {badge_color}; padding: 10px 14px; margin-bottom: 8px; background: rgba(128,128,128,0.08); border-radius: 6px;">
                <div style="font-size: 0.85rem; opacity: 0.8;">{r['Date']} {r['Time']} &nbsp;|&nbsp; {r['League']}</div>
                <div style="font-size: 1.08rem; font-weight: 600; margin: 2px 0;">{r['Fixture']}</div>
                <div style="font-size: 0.9rem;">
                    Odds: <b>{fmt_odd(r.get('Home Odds'))}</b> / <b>{fmt_odd(r.get('Draw Odds'))}</b> / <b>{fmt_odd(r.get('Away Odds'))}</b>{extra_txt}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with st.expander("Full Selections Table", expanded=False):
    st.dataframe(clean_export, hide_index=True, use_container_width=True)

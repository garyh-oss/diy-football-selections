import io
import re
import math
from datetime import datetime
import numpy as np
import pandas as pd
import requests
import streamlit as st
from ltd_engine import get_ltd_qualifiers, load_current_season_and_fixtures

st.set_page_config(
    page_title="DIY Football Selections",
    page_icon="🎯",
    layout="wide",
)

HEADERS = {"User-Agent": "Mozilla/5.0"}

# Default league source buckets (editable in the app's Settings expander)
DEFAULT_MAIN_DIVS = ["E0", "E1", "D1", "I1", "SP1", "F1"]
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
    r_fix = requests.get("https://www.football-data.co.uk/fixtures.csv", headers=HEADERS, timeout=12)
    r_fix.raise_for_status()
    fdf = pd.read_csv(io.BytesIO(r_fix.content), encoding="utf-8-sig", on_bad_lines="skip")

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
                    sdf = pd.read_csv(io.BytesIO(rs.content), encoding="utf-8-sig", on_bad_lines="skip")
                    if {"HomeTeam", "AwayTeam", "HST", "AST"}.issubset(sdf.columns):
                        sdf["HST"] = pd.to_numeric(sdf["HST"], errors="coerce")
                        sdf["AST"] = pd.to_numeric(sdf["AST"], errors="coerce")
                        sdf = sdf.dropna(subset=["HST", "AST"])
                        teams = set(sdf["HomeTeam"].dropna()) | set(sdf["AwayTeam"].dropna())
                        for t in teams:
                            th = sdf[sdf["HomeTeam"] == t].tail(8)
                            ta = sdf[sdf["AwayTeam"] == t].tail(8)
                            sot_for = th["HST"].sum() + ta["AST"].sum()
                            sot_ag = th["AST"].sum() + ta["HST"].sum()
                            if (sot_for + sot_ag) > 0:
                                sotr_lookup[(div, str(t).strip())] = round(sot_for / (sot_for + sot_ag), 3)
                    break
            except Exception:
                continue

    rows = []
    for _, row in fdf.iterrows():
        div = str(row.get("Div", "")).strip()
        h = str(row.get("HomeTeam", "")).strip()
        a = str(row.get("AwayTeam", "")).strip()
        oh = pd.to_numeric(row.get("AvgH") if pd.notna(row.get("AvgH")) else row.get("B365H"), errors="coerce")
        od = pd.to_numeric(row.get("AvgD") if pd.notna(row.get("AvgD")) else row.get("B365D"), errors="coerce")
        oa = pd.to_numeric(row.get("AvgA") if pd.notna(row.get("AvgA")) else row.get("B365A"), errors="coerce")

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
    out["_sort_dt"] = pd.to_datetime(out["Date"] + " " + out["Time"].replace("", "00:00"), dayfirst=True, errors="coerce")
    return out.sort_values(["_sort_dt", "League", "Fixture"]).drop(columns=["_sort_dt"]).reset_index(drop=True)


# ==============================================================================
# 2. FILE / GOOGLE DRIVE LOADER (SUPPORTS DIY LEDGER & FTS POWERBUILDER XLSX)
# ==============================================================================
def normalize_gdrive_url(url):
    url = url.strip()
    m_sheet = re.search(r"/spreadsheets/d/([a-zA-Z0-9-_]+)", url)
    if m_sheet:
        return f"https://docs.google.com/spreadsheets/d/{m_sheet.group(1)}/export?format=xlsx"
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

    # Detect FTS PowerBuilder Updater layout (44+ columns with Home8 / Draw20)
    cols_lower = {str(c).strip().lower() for c in df.columns}
    if df.shape[1] >= 40 and ("home8" in cols_lower or "draw20" in cols_lower):
        return "FTS_PB", df
    return "DIY", df


# ==============================================================================
# 3. STRATEGY FILTER ENGINES
# ==============================================================================
def run_diy_filters(df, af_min_odds, af_max_odds, af_min_diff, af_max_sotr, ht_min_odds, ht_max_odds):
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
    c_diff = pick_col(["FTS Away Difference", "Strength Diff", "Elo Diff", "Away Diff"])
    c_sotr = pick_col(["Away SoTR", "Away_SoTR", "SoTR_A"])
    c_date = pick_col(["Date", "Match Date"])
    c_time = pick_col(["Time", "KO"])
    c_lg = pick_col(["League", "Div", "Competition"])
    c_h = pick_col(["Home", "HomeTeam", "Home Team"])
    c_a = pick_col(["Away", "AwayTeam", "Away Team"])
    c_res = pick_col(["Result", "FTR", "FT Score", "Score"])

    # Keep unplayed rows if a result column exists
    if c_res:
        work = work[work[c_res].isna() | (work[c_res].astype(str).str.strip().isin(["", "nan", "None"]))].copy()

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

    # Strategy 1: Away Fade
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

    # Strategy 2: MAIN HT CS Lay
    ht_mask = (
        (std["Source"] == "MAIN")
        & (std["Home Odds"] >= ht_min_odds)
        & (std["Home Odds"] <= ht_max_odds)
    )
    ht_df = std[ht_mask].copy()
    ht_df["Strategy"] = "MAIN HT CS Lay"
    ht_df["Target Market"] = "Half Time Correct Score"
    ht_df["Target Selection"] = "Any Other / 0-0 / 1-0"
    ht_df["Key Odds"] = ht_df["Home Odds"]

    combined = pd.concat([af_df, ht_df], ignore_index=True)
    return combined, len(std)


def run_fts_pb_filters(df):
    """Apply LTD and Lay Unders filters on an uploaded FTS PowerBuilder .xlsx."""
    # Positional indices matching Excel columns C(2), D(3), E(4), F(5), G(6), T(19), U(20), V(21), W(22), X(23), AC(28), AI(34), AM(38), AN(39), AR(43)
    unplayed = df[df.iloc[:, 43].isna() | (df.iloc[:, 43].astype(str).str.strip() == "")].copy()
    lg = unplayed.iloc[:, 4].astype(str).str.strip()
    t_col = unplayed.iloc[:, 19].astype(str).str.strip()
    u_col = unplayed.iloc[:, 20].astype(str).str.strip()
    v_num = pd.to_numeric(unplayed.iloc[:, 21], errors="coerce")
    w_num = pd.to_numeric(unplayed.iloc[:, 22], errors="coerce")
    x_num = pd.to_numeric(unplayed.iloc[:, 23], errors="coerce")
    ac_num = pd.to_numeric(unplayed.iloc[:, 28], errors="coerce")
    ai_num = pd.to_numeric(unplayed.iloc[:, 34], errors="coerce")
    am_num = pd.to_numeric(unplayed.iloc[:, 38], errors="coerce")
    an_num = pd.to_numeric(unplayed.iloc[:, 39], errors="coerce")

    base = pd.DataFrame({
        "Date": unplayed.iloc[:, 2].astype(str).str.strip(),
        "Time": unplayed.iloc[:, 3].astype(str).str.strip(),
        "League": lg,
        "Home": unplayed.iloc[:, 5].astype(str).str.strip(),
        "Away": unplayed.iloc[:, 6].astype(str).str.strip(),
        "Home Odds": pd.to_numeric(unplayed.iloc[:, 21], errors="coerce"),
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

    lu_mask = (
        lg.isin(["Dutch Eredivisie", "German Bundesliga", "German Bundesliga 2"])
        & (w_num >= 3.86) & (w_num <= 4.2)
        & (x_num >= 1.94) & (x_num <= 7.5)
        & (ac_num > -20)
        & ((ai_num >= 60) | (ai_num <= 19))
        & (am_num <= 7)
        & (an_num >= -1.99) & (an_num <= 11)
    )
    lu_df = base[lu_mask].copy()
    lu_df["Strategy"] = "Lay Unders"
    lu_df["Target Market"] = "Over/Under 2.5 Goals"
    lu_df["Target Selection"] = "Under 2.5 Goals"
    lu_df["Key Odds"] = lu_df["Draw Odds"]

    return pd.concat([ltd_df, lu_df], ignore_index=True), len(unplayed)


@st.cache_data
def to_csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8")


# ==============================================================================
# 4. UI LAYOUT & CONTROLS
# ==============================================================================
hdr1, hdr2 = st.columns([4, 1])
with hdr1:
    st.title("🎯 DIY Football Selections")
    st.caption("Automated strategy shortlists & one-tap CSV exports")
with hdr2:
    st.write("")
    if st.button("🔄 Refresh Live Feed", use_container_width=True):
        fetch_live_fixtures_and_stats.clear()
        st.rerun()

data_mode = st.radio(
    "Data Source",
    options=["Live Auto-Fetch (football-data.co.uk)", "Upload File (.csv / .xlsx) or Google Drive Link"],
    horizontal=True,
)

# Strategy Threshold Settings
with st.expander("Strategy Rules & League Buckets", expanded=False):
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Away Fade Rules (`Source = ALTERNATE`)**")
        af_odds_rng = st.slider("Away Odds Range", 2.0, 25.0, (5.0, 15.0), 0.5)
        af_min_diff = st.number_input("Min Strength / Elo Diff", value=10.0, step=1.0)
        af_max_sotr = st.number_input("Max Away SoTR", value=0.50, min_value=0.0, max_value=1.0, step=0.05)
    with c2:
        st.markdown("**MAIN HT CS Lay Rules (`Source = MAIN`)**")
        ht_odds_rng = st.slider("Home Odds Range", 1.2, 6.0, (2.0, 3.5), 0.1)
        main_divs = st.multiselect("MAIN Leagues", options=list(DIV_NAMES.keys()), default=DEFAULT_MAIN_DIVS)
        alt_divs = st.multiselect("ALTERNATE Leagues", options=list(DIV_NAMES.keys()), default=DEFAULT_ALT_DIVS)

# Load Data Based on Selected Mode
selections_df = pd.DataFrame()
total_scanned = 0

if data_mode == "Live Auto-Fetch (football-data.co.uk)":
    with st.spinner("Pulling upcoming fixtures & rolling SoTR stats..."):
        raw_df = fetch_live_fixtures_and_stats(main_divs, alt_divs)
    if raw_df.empty:
        st.warning("No upcoming fixtures returned right now. Try uploading a file or refreshing later.")
        st.stop()
    selections_df, total_scanned = run_diy_filters(
        raw_df, af_odds_rng[0], af_odds_rng[1], af_min_diff, af_max_sotr, ht_odds_rng[0], ht_odds_rng[1]
    )
else:
    u1, u2 = st.columns(2)
    with u1:
        uploaded = st.file_uploader("Upload DIY Ledger or FTS Workbook", type=["csv", "xlsx"])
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
            st.error(f"Could not download from Drive link (make sure link sharing is set to 'Anyone with the link'): {e}")

    if file_bytes is None:
        st.info("Upload your `.csv` / `.xlsx` file or paste a Google Drive link above to generate your selections.")
        st.stop()

    schema_type, parsed_df = parse_uploaded_workbook(file_bytes, fname)
    if schema_type == "FTS_PB":
        selections_df, total_scanned = run_fts_pb_filters(parsed_df)
    else:
        selections_df, total_scanned = run_diy_filters(
            parsed_df, af_odds_rng[0], af_odds_rng[1], af_min_diff, af_max_sotr, ht_odds_rng[0], ht_odds_rng[1]
        )

# ==============================================================================
# 5. DISPLAY SELECTIONS & CSV DOWNLOAD BUTTONS
# ==============================================================================
st.divider()

strategies_found = selections_df["Strategy"].unique().tolist() if not selections_df.empty else []
k1, k2, k3 = st.columns(3)
k1.metric("Upcoming Matches Scanned", f"{total_scanned:,}")
k2.metric("Total Qualifiers", f"{len(selections_df):,}")
k3.metric("Active Strategies", f"{len(strategies_found)}")

if selections_df.empty:
    st.info("Zero fixtures qualified under the current rules.")
    st.stop()

# Filter pills by strategy
strat_filter = st.multiselect(
    "Show Strategies",
    options=strategies_found,
    default=strategies_found,
)
view_df = selections_df[selections_df["Strategy"].isin(strat_filter)].copy()

# Prepare clean export DataFrames
export_cols = [c for c in ["Date", "Time", "League", "Strategy", "Fixture", "Home Odds", "Draw Odds", "Away Odds", "Strength Diff", "Away SoTR"] if c in view_df.columns]
clean_export = view_df[export_cols].copy()

guardian_export = pd.DataFrame({
    "Date": view_df["Date"],
    "Time": view_df["Time"],
    "Event": view_df["Fixture"],
    "Market": view_df["Target Market"],
    "Selection": view_df["Target Selection"],
    "Strategy": view_df["Strategy"],
    "Reference Odds": view_df["Key Odds"],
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

# Easy-to-read mobile selection cards grouped by strategy
for strat in strat_filter:
    sub = view_df[view_df["Strategy"] == strat]
    st.subheader(f"📌 {strat} ({len(sub)})")
    for _, r in sub.iterrows():
        badge_color = "#10b981" if strat in ("Away Fade", "LTD") else "#3b82f6"
        sotr_txt = f" · Away SoTR: **{r['Away SoTR']:.2f}**" if pd.notna(r.get("Away SoTR")) else ""
        diff_txt = f" · Diff: **{r['Strength Diff']:+.1f}**" if pd.notna(r.get("Strength Diff")) else ""
        st.markdown(
            f"""
            <div style="border-left: 4px solid {badge_color}; padding: 10px 14px; margin-bottom: 8px; background: rgba(128,128,128,0.08); border-radius: 6px;">
                <div style="font-size: 0.85rem; opacity: 0.8;">{r['Date']} {r['Time']} &nbsp;|&nbsp; {r['League']}</div>
                <div style="font-size: 1.08rem; font-weight: 600; margin: 2px 0;">{r['Fixture']}</div>
                <div style="font-size: 0.9rem;">
                    Odds: <b>{r['Home Odds']}</b> / <b>{r['Draw Odds']}</b> / <b>{r['Away Odds']}</b>{diff_txt}{sotr_txt}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with st.expander("Full Selections Table", expanded=False):
    st.dataframe(clean_export, hide_index=True, use_container_width=True)


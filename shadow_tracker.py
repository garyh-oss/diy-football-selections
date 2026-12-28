from datetime import datetime
import io
import math
from pathlib import Path
import numpy as np
import pandas as pd
import requests

HEADERS = {"User-Agent": "Mozilla/5.0"}
CURRENT_SEASON = "2627"
MAIN_DIVS = ["E0", "D1"]
ALT_DIVS = [
    "E1", "E2", "E3", "EC", "SC0", "SC1",
    "D2", "I1", "I2", "SP1", "SP2", "F1", "F2",
    "N1", "B1", "P1", "T1", "G1",
]
ALL_DIVS = sorted(set(MAIN_DIVS) | set(ALT_DIVS))

LOG_FILE = Path("shadow_log.csv")
SUMMARY_FILE = Path("shadow_summary.csv")
FLAT_STAKE = 8.0  # Flat £8 stake / liability benchmark

LOG_COLS = [
    "LogID", "LoggedAt", "Strategy", "Div", "Date", "Time",
    "Home", "Away", "Side", "RefOdds", "FlatStake",
    "Status", "HT_Score", "FT_Score", "Result", "PnL", "Notes",
]


def fetch_csv(session: requests.Session, url: str) -> pd.DataFrame:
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


def odds_to_strength(oh, od, oa):
    if not (pd.notna(oh) and pd.notna(od) and pd.notna(oa) and oh > 1 and od > 1 and oa > 1):
        return np.nan
    inv_sum = (1.0 / oh) + (1.0 / od) + (1.0 / oa)
    p_h = (1.0 / oh) / inv_sum
    p_d = (1.0 / od) / inv_sum
    exp_h = np.clip(p_h + 0.5 * p_d, 0.02, 0.98)
    return round(-400.0 * math.log10((1.0 / exp_h) - 1.0) - 65.0, 1)


def get_colour(pts_list):
    recent = pts_list[-6:]
    if len(recent) < 4:
        return "Grey"
    ave = sum(recent) / len(recent)
    if ave <= 0.8:
        return "Red"
    if ave < 2.0:
        return "Amber"
    return "Green"


def build_team_metrics(session: requests.Session):
    frames = []
    for div in ALL_DIVS:
        df = fetch_csv(session, f"https://www.football-data.co.uk/mmz4281/{CURRENT_SEASON}/{div}.csv")
        if not df.empty and {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"}.issubset(df.columns):
            df["Div"] = div
            frames.append(df)

    if not frames:
        return pd.DataFrame(), {}, {}, {}, {}, {}, {}

    res = pd.concat(frames, ignore_index=True)
    res["Date_dt"] = pd.to_datetime(res["Date"], format="mixed", dayfirst=True, errors="coerce")
    for c in ["FTHG", "FTAG", "HTHG", "HTAG", "HST", "AST"]:
        if c in res.columns:
            res[c] = pd.to_numeric(res[c], errors="coerce")
    res = res.dropna(subset=["Date_dt", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]).sort_values("Date_dt")

    pts_hist, sotr_hist, sot_total_hist, fh_goal_hist, last_played = {}, {}, {}, {}, {}
    elo = {}

    for _, m in res.iterrows():
        h, a = str(m["HomeTeam"]).strip(), str(m["AwayTeam"]).strip()
        d_dt = m["Date_dt"]
        eh, ea = elo.get(h, 1500.0), elo.get(a, 1500.0)
        res_h = 1.0 if m["FTR"] == "H" else (0.5 if m["FTR"] == "D" else 0.0)
        exp_h = 1.0 / (1.0 + 10.0 ** ((ea - (eh + 65.0)) / 400.0))
        elo[h] = eh + 30.0 * (res_h - exp_h)
        elo[a] = ea + 30.0 * ((1.0 - res_h) - (1.0 - exp_h))

        pts_hist.setdefault(h, []).append(3 if m["FTR"] == "H" else (1 if m["FTR"] == "D" else 0))
        pts_hist.setdefault(a, []).append(3 if m["FTR"] == "A" else (1 if m["FTR"] == "D" else 0))

        if pd.notna(m.get("HST")) and pd.notna(m.get("AST")):
            tot = m["HST"] + m["AST"]
            if tot > 0:
                sotr_hist.setdefault(h, []).append(m["HST"] / tot)
                sotr_hist.setdefault(a, []).append(m["AST"] / tot)
                sot_total_hist.setdefault(h, []).append(tot)
                sot_total_hist.setdefault(a, []).append(tot)

        if pd.notna(m.get("HTHG")) and pd.notna(m.get("HTAG")):
            had_fh_goal = 1 if (m["HTHG"] + m["HTAG"]) > 0 else 0
            fh_goal_hist.setdefault(h, []).append(had_fh_goal)
            fh_goal_hist.setdefault(a, []).append(had_fh_goal)

        last_played[h] = d_dt
        last_played[a] = d_dt

    return res, elo, pts_hist, sotr_hist, sot_total_hist, fh_goal_hist, last_played


def load_log() -> pd.DataFrame:
    if LOG_FILE.exists():
        return pd.read_csv(LOG_FILE)
    return pd.DataFrame(columns=LOG_COLS)


def first_num(row, cols):
    for c in cols:
        if c in row.index and pd.notna(row[c]):
            try:
                return float(row[c])
            except Exception:
                continue
    return np.nan


def append_new_signals(log_df: pd.DataFrame, fixtures: pd.DataFrame, metrics) -> pd.DataFrame:
    _, elo, pts_hist, sotr_hist, sot_total_hist, fh_goal_hist, last_played = metrics
    existing_ids = set(log_df["LogID"].astype(str)) if not log_df.empty else set()
    now_str = datetime.utcnow().strftime("%Y-%m-%d %H:%M")
    new_rows = []

    def add_signal(strategy, div, date_s, time_s, h, a, side, ref_odds, notes=""):
        lid = f"{strategy}|{date_s}|{h}|{a}"
        if lid in existing_ids or pd.isna(ref_odds) or ref_odds <= 1.01:
            return
        existing_ids.add(lid)
        new_rows.append({
            "LogID": lid,
            "LoggedAt": now_str,
            "Strategy": strategy,
            "Div": div,
            "Date": date_s,
            "Time": time_s,
            "Home": h,
            "Away": a,
            "Side": side,
            "RefOdds": round(float(ref_odds), 2),
            "FlatStake": FLAT_STAKE,
            "Status": "OPEN",
            "HT_Score": "",
            "FT_Score": "",
            "Result": "",
            "PnL": np.nan,
            "Notes": notes,
        })

    if fixtures.empty:
        return log_df

    fixtures = fixtures[fixtures["Div"].isin(ALL_DIVS)].copy()
    for _, r in fixtures.iterrows():
        div = str(r.get("Div", "")).strip()
        date_s = str(r.get("Date", "")).strip()
        time_s = str(r.get("Time", "")).strip()
        h = str(r.get("HomeTeam", "")).strip()
        a = str(r.get("AwayTeam", "")).strip()
        m_dt = pd.to_datetime(date_s, format="mixed", dayfirst=True, errors="coerce")

        oh = first_num(r, ["BFEH", "AvgH", "B365H"])
        od = first_num(r, ["BFED", "AvgD", "B365D"])
        oa = first_num(r, ["BFEA", "AvgA", "B365A"])
        ou_u25 = first_num(r, ["BFE<2.5", "Avg<2.5", "B365<2.5"])
        oh_close = first_num(r, ["AvgCH", "B365CH", "PSCH"])

        s_diff = odds_to_strength(oh, od, oa)
        a_sotr = float(np.mean(sotr_hist[a][-8:])) if len(sotr_hist.get(a, [])) >= 4 else np.nan
        h_sotr = float(np.mean(sotr_hist[h][-8:])) if len(sotr_hist.get(h, [])) >= 4 else np.nan
        h_col = get_colour(pts_hist.get(h, []))
        a_col = get_colour(pts_hist.get(a, []))

        # 1. Away Fade - MAIN league expansion
        if div in MAIN_DIVS and 5.0 <= oa <= 15.0 and pd.notna(s_diff) and s_diff >= 10.0 and pd.notna(a_sotr) and a_sotr <= 0.50:
            add_signal("AF_MAIN_EXPAND", div, date_s, time_s, h, a, "LAY_AWAY", oa, f"diff={s_diff}, a_sotr={a_sotr:.2f}")

        # 2. Away Fade - Stricter SoTR <= 0.45
        if div in ALT_DIVS and 5.0 <= oa <= 15.0 and pd.notna(s_diff) and s_diff >= 10.0 and pd.notna(a_sotr) and a_sotr <= 0.45:
            add_signal("AF_STRICT_SOTR", div, date_s, time_s, h, a, "LAY_AWAY", oa, f"diff={s_diff}, a_sotr={a_sotr:.2f}")

        # 3. LTD - Green Home only
        if h_col == "Green" and a_col == "Amber" and pd.notna(oh) and oh <= 2.80 and pd.notna(od) and (3.50 < od <= 6.00) and pd.notna(h_sotr) and pd.notna(a_sotr) and (h_sotr - a_sotr) >= 0.10:
            add_signal("LTD_GREEN_HOME", div, date_s, time_s, h, a, "LAY_DRAW", od, f"sotr_diff={h_sotr-a_sotr:.3f}")

        # 4. Under 2.5 Stalemate
        h_tot_sot = float(np.mean(sot_total_hist[h][-6:])) if len(sot_total_hist.get(h, [])) >= 4 else np.nan
        a_tot_sot = float(np.mean(sot_total_hist[a][-6:])) if len(sot_total_hist.get(a, [])) >= 4 else np.nan
        if pd.notna(h_tot_sot) and pd.notna(a_tot_sot) and ((h_tot_sot + a_tot_sot) / 2.0) < 7.0 and pd.notna(ou_u25) and 1.80 <= ou_u25 <= 2.20:
            add_signal("UNDER_25_STALEMATE", div, date_s, time_s, h, a, "BACK_UNDER25", ou_u25, f"avg_sot={(h_tot_sot+a_tot_sot)/2:.2f}")

        # 5. HT 0-0 LTD candidate (settled only if HT is 0-0)
        if pd.notna(oh) and 1.40 <= oh <= 1.90 and pd.notna(od) and od > 2.50:
            add_signal("HT_00_LTD", div, date_s, time_s, h, a, "LAY_DRAW_IF_HT00", 2.80, f"pre_H={oh}")

        # 6. CLV Steam Chaser (Home implied prob shortens >= 3%)
        if pd.notna(oh) and pd.notna(oh_close) and oh > 1.0 and oh_close > 1.0:
            prob_move = (1.0 / oh_close) - (1.0 / oh)
            if prob_move >= 0.03:
                add_signal("CLV_STEAM_HOME", div, date_s, time_s, h, a, "BACK_HOME", oh_close, f"move={prob_move:+.3f}")

        # 7. First-Half Over 0.5 Goals
        h_fh = float(np.mean(fh_goal_hist[h][-8:])) if len(fh_goal_hist.get(h, [])) >= 5 else np.nan
        a_fh = float(np.mean(fh_goal_hist[a][-8:])) if len(fh_goal_hist.get(a, [])) >= 5 else np.nan
        if pd.notna(h_fh) and pd.notna(a_fh) and h_fh >= 0.70 and a_fh >= 0.70:
            add_signal("FH_OVER_05", div, date_s, time_s, h, a, "BACK_FH_O05", 1.40, f"h_fh={h_fh:.2f}, a_fh={a_fh:.2f}")

        # 8. Fatigue / Schedule Congestion Fade
        if pd.notna(m_dt) and h in last_played and a in last_played:
            h_rest = (m_dt - last_played[h]).days
            a_rest = (m_dt - last_played[a]).days
            if 0 < a_rest <= 3 and h_rest >= 6 and pd.notna(oa) and 1.50 <= oa <= 10.0:
                add_signal("FATIGUE_FADE_AWAY", div, date_s, time_s, h, a, "LAY_AWAY", oa, f"h_rest={h_rest}d, a_rest={a_rest}d")

    if new_rows:
        log_df = pd.concat([log_df, pd.DataFrame(new_rows)], ignore_index=True)
    return log_df


def settle_open_signals(log_df: pd.DataFrame, res_df: pd.DataFrame) -> pd.DataFrame:
    if log_df.empty or res_df.empty:
        return log_df

    lookup = {}
    for _, m in res_df.iterrows():
        key = (str(m["Date"]).strip(), str(m["HomeTeam"]).strip(), str(m["AwayTeam"]).strip())
        lookup[key] = m

    for idx, row in log_df.iterrows():
        if row["Status"] != "OPEN":
            continue
        key = (str(row["Date"]).strip(), str(row["Home"]).strip(), str(row["Away"]).strip())
        if key not in lookup:
            continue

        m = lookup[key]
        fthg, ftag = int(m["FTHG"]), int(m["FTAG"])
        ftr = str(m["FTR"]).strip()
        ht_ok = pd.notna(m.get("HTHG")) and pd.notna(m.get("HTAG"))
        hthg = int(m["HTHG"]) if ht_ok else None
        htag = int(m["HTAG"]) if ht_ok else None

        side = row["Side"]
        odds = float(row["RefOdds"])
        stake = float(row["FlatStake"])
        lay_stake = stake / (odds - 1.0) if odds > 1.0 else 0.0
        pnl = 0.0
        outcome = "VOID"

        if side == "LAY_AWAY":
            pnl = round(lay_stake * 0.98, 2) if ftr != "A" else round(-stake, 2)
            outcome = "WIN" if ftr != "A" else "LOSS"
        elif side == "LAY_DRAW":
            pnl = round(lay_stake * 0.98, 2) if ftr != "D" else round(-stake, 2)
            outcome = "WIN" if ftr != "D" else "LOSS"
        elif side == "BACK_HOME":
            pnl = round(stake * (odds - 1.0) * 0.98, 2) if ftr == "H" else round(-stake, 2)
            outcome = "WIN" if ftr == "H" else "LOSS"
        elif side == "BACK_UNDER25":
            hit = (fthg + ftag) < 2.5
            pnl = round(stake * (odds - 1.0) * 0.98, 2) if hit else round(-stake, 2)
            outcome = "WIN" if hit else "LOSS"
        elif side == "BACK_FH_O05" and ht_ok:
            hit = (hthg + htag) > 0
            pnl = round(stake * (odds - 1.0) * 0.98, 2) if hit else round(-stake, 2)
            outcome = "WIN" if hit else "LOSS"
        elif side == "LAY_DRAW_IF_HT00" and ht_ok:
            if hthg == 0 and htag == 0:
                pnl = round(lay_stake * 0.98, 2) if ftr != "D" else round(-stake, 2)
                outcome = "WIN" if ftr != "D" else "LOSS"
            else:
                pnl = 0.0
                outcome = "NO_TRIGGER"

        log_df.at[idx, "HT_Score"] = f"{hthg}-{htag}" if ht_ok else ""
        log_df.at[idx, "FT_Score"] = f"{fthg}-{ftag}"
        log_df.at[idx, "Result"] = outcome
        log_df.at[idx, "PnL"] = pnl
        log_df.at[idx, "Status"] = "SETTLED"

    return log_df


def write_summary(log_df: pd.DataFrame):
    if log_df.empty:
        return
    rows = []
    for strat, grp in log_df.groupby("Strategy"):
        settled = grp[grp["Status"] == "SETTLED"]
        active = settled[settled["Result"].isin(["WIN", "LOSS"])]
        wins = int((active["Result"] == "WIN").sum())
        n = len(active)
        pnl = float(active["PnL"].sum()) if n > 0 else 0.0
        staked = float(active["FlatStake"].sum()) if n > 0 else 0.0
        rows.append({
            "Strategy": strat,
            "TotalLogged": len(grp),
            "Open": int((grp["Status"] == "OPEN").sum()),
            "Settled_WL": n,
            "Wins": wins,
            "StrikeRate_%": round(100.0 * wins / n, 1) if n > 0 else 0.0,
            "AvgOdds": round(float(active["RefOdds"].mean()), 2) if n > 0 else 0.0,
            "Net_PnL_GBP": round(pnl, 2),
            "ROI_%": round(100.0 * pnl / staked, 2) if staked > 0 else 0.0,
        })
    pd.DataFrame(rows).sort_values("Net_PnL_GBP", ascending=False).to_csv(SUMMARY_FILE, index=False)


def main():
    session = requests.Session()
    session.headers.update(HEADERS)
    metrics = build_team_metrics(session)
    res_df = metrics[0]
    fixtures = fetch_csv(session, "https://www.football-data.co.uk/fixtures.csv")

    log_df = load_log()
    log_df = append_new_signals(log_df, fixtures, metrics)
    log_df = settle_open_signals(log_df, res_df)
    log_df.to_csv(LOG_FILE, index=False)
    write_summary(log_df)


if __name__ == "__main__":
    main()

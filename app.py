from flask import Flask, render_template, jsonify, request
import pandas as pd
from pathlib import Path
import re, os, csv

app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent
IPL_FOLDER = BASE_DIR / "dataset" / "IPL"
EXCLUDED = ["run out", "retired hurt", "retired out", "obstructing the field"]

def clean_columns(df):
    df.columns = [re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_") for c in df.columns]
    return df

def get_col(df, names):
    for n in names:
        if n in df.columns:
            return pd.to_numeric(df[n], errors="coerce").fillna(0)
    return pd.Series(0, index=df.index)

def get_text(df, names, default="Unknown"):
    for n in names:
        if n in df.columns:
            return df[n].fillna(default).astype(str)
    return pd.Series(default, index=df.index)

def load_ipl_data():
    all_data = []
    if not IPL_FOLDER.exists():
        print("IPL folder not found:", IPL_FOLDER)
        return pd.DataFrame()
    files = [f for f in IPL_FOLDER.rglob("*.csv") if "_info" not in f.stem.lower()]
    print("IPL CSV files found:", len(files))
    for file in files:
        try:
            df = clean_columns(pd.read_csv(file, low_memory=False))
            if df.empty:
                continue
            match_col = next((c for c in ["match_id", "id"] if c in df.columns), None)
            df["match_id"] = df[match_col].astype(str) if match_col else file.stem
            df["batter"] = get_text(df, ["striker", "batter", "batsman"])
            df["bowler"] = get_text(df, ["bowler"])
            df["batting_team"] = get_text(df, ["batting_team"])
            df["bat_runs"] = get_col(df, ["runs_off_bat", "batsman_runs", "batter_runs"])
            df["extras"] = get_col(df, ["extras"])
            df["total_runs"] = get_col(df, ["total_runs"]) if "total_runs" in df.columns else df["bat_runs"] + df["extras"]
            df["fours"] = (df["bat_runs"] == 4).astype(int)
            df["sixes"] = (df["bat_runs"] == 6).astype(int)
            df["wides"] = get_col(df, ["wides", "wide"])
            df["balls_faced"] = (df["wides"] == 0).astype(int)
            if "wicket_type" in df.columns:
                wicket_type = df["wicket_type"].fillna("").astype(str).str.lower()
                df["wicket"] = (wicket_type.str.strip() != "").astype(int)
            else:
                wicket_type = pd.Series("", index=df.index)
                dismissed = get_text(df, ["player_dismissed"], "")
                df["wicket"] = (dismissed.str.strip() != "").astype(int)
            df["wicket_type"] = wicket_type
            all_data.append(df)
        except Exception as e:
            print("Error reading", file.name, ":", e)
    if not all_data:
        return pd.DataFrame()
    return pd.concat(all_data, ignore_index=True).drop_duplicates(ignore_index=True)

print("\nLoading IPL cricket data...")
IPL_DATA = load_ipl_data()
print("IPL delivery records loaded:", len(IPL_DATA))

def load_match_info():
    info = {}
    for root, dirs, files in os.walk(IPL_FOLDER):
        for file in files:
            if not file.endswith("_info.csv"):
                continue
            data = {"teams": []}
            with open(os.path.join(root, file), encoding="utf-8") as f:
                for row in csv.reader(f):
                    if len(row) < 3 or row[0] != "info":
                        continue
                    key, values = row[1], row[2:]
                    if key == "team":
                        data["teams"].append(values[0])
                    elif key in ("date", "season", "venue", "city", "match_id", "player_of_match", "winner", "toss_winner", "toss_decision"):
                        data[key] = values[0]
            if "match_id" in data:
                info[str(data["match_id"])] = data
    print("Match info loaded:", len(info))
    return info

MATCH_INFO = load_match_info()

def top_names(df):
    if df.empty:
        return "-", "-"
    bat = df.groupby("batter")["bat_runs"].sum()
    bw = df[(df["wicket"] == 1) & (~df["wicket_type"].isin(EXCLUDED))].groupby("bowler").size()
    return (f"{bat.idxmax()} ({int(bat.max())} runs)" if len(bat) else "-",
            f"{bw.idxmax()} ({int(bw.max())} wickets)" if len(bw) else "-")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/api/stats")
def stats():
    if IPL_DATA.empty:
        return jsonify({"error": "No IPL data found. Check dataset/IPL folder."})
    df = IPL_DATA.copy()
    batting = df.groupby("batter").agg(runs=("bat_runs","sum"), fours=("fours","sum"),
        sixes=("sixes","sum"), balls=("balls_faced","sum"), matches=("match_id","nunique")).reset_index()
    batting["strike_rate"] = batting.apply(lambda x: round(x["runs"]*100/x["balls"], 2) if x["balls"] else 0, axis=1)
    df["bowler_wickets"] = ((df["wicket"] == 1) & (~df["wicket_type"].isin(EXCLUDED))).astype(int)
    bowling = df.groupby("bowler").agg(wickets=("bowler_wickets","sum"),
        runs_conceded=("total_runs","sum"), matches=("match_id","nunique")).reset_index()
    teams = df.groupby("batting_team")["total_runs"].sum().sort_values(ascending=False)
    return jsonify({
        "matches": int(df["match_id"].nunique()), "total_runs": int(df["total_runs"].sum()),
        "wickets": int(df["wicket"].sum()), "fours": int(df["fours"].sum()),
        "sixes": int(df["sixes"].sum()),
        "players": int(len(set(df["batter"]) | set(df["bowler"]))),
        "top_batters": batting.sort_values("runs", ascending=False).head(10).to_dict("records"),
        "top_bowlers": bowling.sort_values("wickets", ascending=False).head(10).to_dict("records"),
        "team_runs": [{"team": str(t), "runs": int(r)} for t, r in teams.items() if t != "Unknown"]
    })

@app.route("/api/player")
def player():
    q = request.args.get("name", "").strip().lower()
    if not q or IPL_DATA.empty:
        return jsonify({"found": False})
    df = IPL_DATA
    alias = {"virat":"kohli","dhoni":"dhoni","rohit":"sharma","rahul":"rahul","hardik":"pandya","bumrah":"bumrah","rishabh":"pant","shubman":"gill"}
    q = alias.get(q, q)
    cand = [n for n in set(df["batter"]) | set(df["bowler"]) if q in n.lower()]
    if not cand:
        return jsonify({"found": False})
    match = max(cand, key=lambda n: df[df["batter"] == n]["bat_runs"].sum())
    bat, bowl = df[df["batter"] == match], df[df["bowler"] == match]
    per_match = bat.groupby("match_id")["bat_runs"].sum()
    runs, balls = int(bat["bat_runs"].sum()), int(bat["balls_faced"].sum())
    history = []
    for mid in set(bat["match_id"]) | set(bowl["match_id"]):
        info = MATCH_INFO.get(str(mid), {})
        b, w = bat[bat["match_id"] == mid], bowl[bowl["match_id"] == mid]
        my_team = b["batting_team"].iloc[0] if len(b) else ""
        teams = info.get("teams", [])
        history.append({
            "date": info.get("date",""), "season": info.get("season",""),
            "venue": info.get("venue",""), "city": info.get("city",""),
            "my_team": my_team,
            "opponent": next((t for t in teams if t != my_team), " / ".join(teams)),
            "winner": info.get("winner",""), "player_of_match": info.get("player_of_match",""),
            "runs": int(b["bat_runs"].sum()) if len(b) else 0,
            "balls": int(b["balls_faced"].sum()) if len(b) else 0,
            "fours": int(b["fours"].sum()) if len(b) else 0,
            "sixes": int(b["sixes"].sum()) if len(b) else 0,
            "wickets": int(((w["wicket"]==1) & (~w["wicket_type"].isin(EXCLUDED))).sum()) if len(w) else 0
        })
    history.sort(key=lambda x: x["date"], reverse=True)
    outs = int((bat["wicket"] == 1).sum())
    wkts = int(((bowl["wicket"]==1) & (~bowl["wicket_type"].isin(EXCLUDED))).sum())
    bowl_runs, bowl_balls = int(bowl["total_runs"].sum()), int(bowl["balls_faced"].sum())
    return jsonify({
        "found": True, "name": match,
        "teams": sorted(set(bat["batting_team"]) - {"Unknown"}),
        "matches": int(len(set(bat["match_id"]) | set(bowl["match_id"]))),
        "runs": runs, "balls": balls,
        "fours": int(bat["fours"].sum()), "sixes": int(bat["sixes"].sum()),
        "strike_rate": round(runs*100/balls, 2) if balls else 0,
        "batting_average": round(runs/outs, 2) if outs else runs,
        "highest": int(per_match.max()) if len(per_match) else 0,
        "fifties": int(((per_match >= 50) & (per_match < 100)).sum()),
        "hundreds": int((per_match >= 100).sum()),
        "wickets": wkts,
        "economy": round(bowl_runs*6/bowl_balls, 2) if bowl_balls else 0,
        "bowling_average": round(bowl_runs/wkts, 2) if wkts else 0,
        "history": history
    })

@app.route("/api/matches")
def matches():
    season = request.args.get("season", "")
    result = [{"id": mid, "team1": i["teams"][0], "team2": i["teams"][1], "date": i.get("date","")}
              for mid, i in MATCH_INFO.items()
              if str(i.get("season","")).startswith(season) and len(i.get("teams", [])) >= 2]
    result.sort(key=lambda x: x["date"])
    return jsonify(result)

@app.route("/api/match")
def match_detail():
    mid = str(request.args.get("id", ""))
    info = MATCH_INFO.get(mid, {})
    df = IPL_DATA[IPL_DATA["match_id"].astype(str) == mid].copy()
    if df.empty or len(info.get("teams", [])) < 2:
        return jsonify({"found": False})
    team1, team2 = info["teams"][0], info["teams"][1]
    def score(team):
        t = df[df["batting_team"] == team]
        return f"{int(t['total_runs'].sum())}/{int(t['wicket'].sum())}" if len(t) else "-"
    bat = df.groupby(["batter","batting_team"]).agg(runs=("bat_runs","sum"), balls=("balls_faced","sum"), fours=("fours","sum")).reset_index()
    b = bat.sort_values("runs", ascending=False).iloc[0]
    df["bw"] = ((df["wicket"]==1) & (~df["wicket_type"].isin(EXCLUDED))).astype(int)
    bowl = df.groupby("bowler").agg(wickets=("bw","sum"), runs=("total_runs","sum"), balls=("balls_faced","sum")).reset_index()
    w = bowl.sort_values(["wickets","runs"], ascending=[False, True]).iloc[0]
    return jsonify({
        "found": True, "team1": team1, "team2": team2,
        "score1": score(team1), "score2": score(team2),
        "venue": info.get("venue",""), "city": info.get("city",""), "date": info.get("date",""),
        "winner": info.get("winner",""), "player_of_match": info.get("player_of_match",""),
        "toss": info.get("toss_winner",""),
        "top_bat": {"name": b["batter"], "team": b["batting_team"], "runs": int(b["runs"]),
                    "balls": int(b["balls"]), "fours": int(b["fours"]),
                    "strike_rate": round(b["runs"]*100/b["balls"], 2) if b["balls"] else 0},
        "top_bowl": {"name": w["bowler"], "team": "", "wickets": int(w["wickets"]),
                     "runs": int(w["runs"]), "overs": round(w["balls"]/6, 1),
                     "economy": round(w["runs"]*6/w["balls"], 2) if w["balls"] else 0}
    })

@app.route("/api/lists")
def lists():
    return jsonify({
        "teams": sorted(set(IPL_DATA["batting_team"]) - {"Unknown"}),
        "grounds": sorted({i.get("venue","") for i in MATCH_INFO.values() if i.get("venue")})
    })

@app.route("/api/team")
def team_detail():
    name = request.args.get("name", "")
    df = IPL_DATA[IPL_DATA["batting_team"] == name]
    played = sum(1 for i in MATCH_INFO.values() if name in i.get("teams", []))
    wins = sum(1 for i in MATCH_INFO.values() if i.get("winner") == name)
    bat, bowl = top_names(df)
    return jsonify({"team": name, "matches": played, "wins": wins,
        "win_pct": round(wins*100/played, 1) if played else 0,
        "runs": int(df["total_runs"].sum()), "wickets": int(df["wicket"].sum()),
        "fours": int(df["fours"].sum()), "sixes": int(df["sixes"].sum()),
        "top_bat": bat, "top_bowl": bowl})

@app.route("/api/season")
def season_detail():
    year = request.args.get("year", "")
    ids = [m for m, i in MATCH_INFO.items() if str(i.get("season","")).startswith(year)]
    df = IPL_DATA[IPL_DATA["match_id"].astype(str).isin(ids)]
    bat, bowl = top_names(df)
    finals = [i for i in MATCH_INFO.values() if str(i.get("season","")).startswith(year)]
    champion = max(finals, key=lambda x: x.get("date","")).get("winner","") if finals else ""
    return jsonify({"season": year, "matches": len(ids), "runs": int(df["total_runs"].sum()),
        "avg_runs": round(df["total_runs"].sum()/len(ids), 1) if ids else 0,
        "wickets": int(df["wicket"].sum()), "fours": int(df["fours"].sum()),
        "sixes": int(df["sixes"].sum()), "top_bat": bat, "top_bowl": bowl, "champion": champion})

@app.route("/api/ground")
def ground_detail():
    name = request.args.get("name", "")
    ids = [m for m, i in MATCH_INFO.items() if i.get("venue") == name]
    df = IPL_DATA[IPL_DATA["match_id"].astype(str).isin(ids)]
    bat, bowl = top_names(df)
    city = next((i.get("city","") for i in MATCH_INFO.values() if i.get("venue") == name), "")
    return jsonify({"ground": name, "city": city, "matches": len(ids),
        "runs": int(df["total_runs"].sum()),
        "avg_runs": round(df["total_runs"].sum()/len(ids), 1) if ids else 0,
        "wickets": int(df["wicket"].sum()), "fours": int(df["fours"].sum()),
        "sixes": int(df["sixes"].sum()), "top_bat": bat})

@app.route("/api/analysis")
def analysis():
    df = IPL_DATA.copy()
    match_totals = df.groupby("match_id")["total_runs"].sum()
    trend = []
    for year in range(2008, 2027):
        ids = [m for m, i in MATCH_INFO.items() if str(i.get("season","")).startswith(str(year))]
        if not ids:
            continue
        s = df[df["match_id"].astype(str).isin(ids)]
        trend.append({"season": year, "matches": len(ids), "runs": int(s["total_runs"].sum()),
                      "avg_runs": round(s["total_runs"].sum()/len(ids), 1),
                      "sixes": int(s["sixes"].sum()), "wickets": int(s["wicket"].sum())})
    bat_first_win = chase_win = toss_win = total = 0
    first_bat = df.groupby(df["match_id"].astype(str))["batting_team"].first()
    for mid, info in MATCH_INFO.items():
        if info.get("winner") and str(mid) in first_bat:
            total += 1
            if first_bat[str(mid)] == info["winner"]:
                bat_first_win += 1
            else:
                chase_win += 1
            if info.get("toss_winner") == info["winner"]:
                toss_win += 1
    teams = []
    for team in sorted(set(df["batting_team"]) - {"Unknown"}):
        played = sum(1 for i in MATCH_INFO.values() if team in i.get("teams", []))
        wins = sum(1 for i in MATCH_INFO.values() if i.get("winner") == team)
        if played:
            teams.append({"team": team, "played": played, "wins": wins,
                          "win_pct": round(wins*100/played, 1)})
    teams.sort(key=lambda x: x["win_pct"], reverse=True)
    return jsonify({
        "mean_match_runs": round(float(match_totals.mean()), 1),
        "median_match_runs": float(match_totals.median()),
        "std_match_runs": round(float(match_totals.std()), 1),
        "highest_match_runs": int(match_totals.max()),
        "lowest_match_runs": int(match_totals.min()),
        "bat_first_win_pct": round(bat_first_win*100/total, 1) if total else 0,
        "chase_win_pct": round(chase_win*100/total, 1) if total else 0,
        "toss_win_pct": round(toss_win*100/total, 1) if total else 0,
        "trend": trend, "teams": teams
    })
@app.route("/api/upload", methods=["POST"])
def upload_csv():
    global IPL_DATA, MATCH_INFO
    if "file" not in request.files:
        return jsonify({"ok": False, "msg": "No file selected"})
    file = request.files["file"]
    if not file.filename.lower().endswith(".csv"):
        return jsonify({"ok": False, "msg": "Only CSV file allowed"})
    upload_folder = IPL_FOLDER / "uploads"
    upload_folder.mkdir(parents=True, exist_ok=True)
    file.save(upload_folder / file.filename)
    IPL_DATA = load_ipl_data()
    MATCH_INFO = load_match_info()
    return jsonify({"ok": True, "msg": file.filename + " uploaded. Total records: " + str(len(IPL_DATA))})
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
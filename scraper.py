#!/usr/bin/env python3
"""
FIFA Oracle — Scraper v4
=========================
scraper.py

Strategy:
  1. Poll pre-game odds from 1xBet API (stable, no anti-scrape issues)
  2. Track which matches were "upcoming" last poll
  3. When they disappear from live feed → fetch result from results endpoint
  4. Feed results into engine → ratings improve over time

Run:
  python scraper.py          # live mode
  python scraper.py --demo   # demo data
  python scraper.py --once   # single fetch
"""

import json, time, os, sys, argparse, random, gzip, zlib
import urllib.request, urllib.parse, http.cookiejar
from datetime import datetime
from collections import defaultdict
from curl_cffi import requests as cf_requests
from engine import PredictionEngine
cf_session = cf_requests.Session(impersonate="chrome110")
# ── CONFIG ────────────────────────────────────────────────────────────────────
OUTPUT_FILE   = "live_data.json"
POLL_INTERVAL = 12   # seconds

# 1xBet API — pre-game odds (stable, not WebSocket)
API_BASE = "https://1xbet.co.ke/service-api"

# Headers in Chrome's exact order to avoid fingerprinting
HEADERS = {
    "Accept": "application/json, text/plain, */*",
    "Accept-Encoding": "gzip, deflate, br",
    "Accept-Language": "en-GB,en;q=0.9",
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "Origin": "https://1xbet.co.ke",
    "Pragma": "no-cache",
    "Referer": "https://1xbet.co.ke/en/live/fifa",
    "Sec-Ch-Ua": '"Chromium";v="122", "Not(A:Brand";v="24", "Google Chrome";v="122"',
    "Sec-Ch-Ua-Mobile": "?0",
    "Sec-Ch-Ua-Platform": '"Windows"',
    "Sec-Fetch-Dest": "empty",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Site": "same-origin",
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "X-Requested-With": "XMLHttpRequest",
}

# FIFA sport ID = 85, these are the championship IDs
FIFA_LEAGUES = {
    2648573: "FC 24. 4x4. England Championship",
    2648574: "FC 24. 4x4. Champions League",
    2648575: "FC 24. 4x4. Conference League",
    2648576: "FC 24. 4x4. Europa League",
    2648577: "FC 24. 5x5 Rush. Superleague",
    2844289: "FC 25. 5x5 Rush. Superleague",
    2844290: "FC 25. 4x4. England Championship",
    2866845: "FC 25. Spain Championship",
    2902601: "FC 25. Spain Championship 2",
}

# ── STATE ─────────────────────────────────────────────────────────────────────
engine        = PredictionEngine()
prev_upcoming = {}
prev_live     = {}

# urllib opener with cookie support (replaces requests.Session)
cookie_jar = http.cookiejar.CookieJar()
opener = urllib.request.build_opener(
    urllib.request.HTTPCookieProcessor(cookie_jar)
)

def init_session():
    try:
        print("[api] Initialising session...")
        # Hit the FIFA live page to pick up session cookies
        req = urllib.request.Request(
            "https://1xbet.co.ke/en/live/fifa",
            headers=HEADERS
        )
        opener.open(req, timeout=15)
        # Also hit the sports page (browser does this too)
        req2 = urllib.request.Request(
            "https://1xbet.co.ke/en/live/football",
            headers=HEADERS
        )
        opener.open(req2, timeout=15)
        print("[api] Session ready ✓")
    except Exception as e:
        print(f"[api] Session init warning: {e}")

# ── API CALLS ─────────────────────────────────────────────────────────────────

def api_get(path, params=""):
    """Fetch endpoint — curl_cffi handles decompression automatically."""
    url = f"{API_BASE}/{path}?{params}"
    r = cf_session.get(url, timeout=12)
    r.raise_for_status()
    
    text = r.text.strip()
    if not text:
        raise ValueError("Empty response")
    return json.loads(text)


def fetch_upcoming():
    """Fetch pre-game matches with full odds."""
    champs = ",".join(str(c) for c in FIFA_LEAGUES)
    try:
        data = api_get(
            "LiveFeed/Get1x2_VZip",
            f"sports=85&champs={champs}&count=40"
            f"&lng=en&gr=656&mode=4"
            f"&country=87&partner=61"
            f"&getEmpty=true&virtualSports=true&noFilterBlockEvent=true"
        )
        events = data if isinstance(data, list) else data.get("Value", data.get("value", []))
        return [e for e in events if isinstance(e, dict)]
    except Exception as e:
        print(f"[api] fetch_upcoming error: {e}")
        return []
# ── PARSE ─────────────────────────────────────────────────────────────────────

def parse_event(ev):
    """Extract clean match data from raw API event."""
    sc  = ev.get("SC", {})
    fs  = sc.get("FS", {})
    sls = sc.get("SLS", "")
    cp  = sc.get("CP")  # current period — None if not started

    score_h = fs.get("S1")
    score_a = fs.get("S2")

    if cp is not None and score_h is not None:
        status = "live"
    elif "Starting in" in sls or sls == "" or cp is None:
        status = "upcoming"
    else:
        status = "upcoming"

    # Parse odds
    odds = {"h": None, "d": None, "a": None,
            "ou_line": None, "ou_over": None, "ou_under": None,
            "hcap_line": None, "hcap_h": None, "hcap_a": None,
            "all_ou": [], "all_hcap": []}

    for item in ev.get("E", []):
        g, t, c, p = item.get("G"), item.get("T"), item.get("C"), item.get("P")
        ce = item.get("CE") == 1
        if g == 1:
            if t == 1: odds["h"] = c
            if t == 2: odds["d"] = c
            if t == 3: odds["a"] = c
        elif g == 17 and ce:
            odds["ou_line"] = p
            if t == 9:  odds["ou_over"]  = c
            if t == 10: odds["ou_under"] = c
        elif g == 2 and ce:
            odds["hcap_line"] = p
            if t == 7: odds["hcap_h"] = c
            if t == 8: odds["hcap_a"] = c

    # Full O/U table from AE
    for ae in ev.get("AE", []):
        g = ae.get("G")
        for item in ae.get("ME", []):
            t, c, p = item.get("T"), item.get("C"), item.get("P")
            ce = item.get("CE") == 1
            if g == 17:
                ex = next((x for x in odds["all_ou"] if x["line"] == p), None)
                if not ex:
                    ex = {"line": p, "over": None, "under": None}
                    odds["all_ou"].append(ex)
                if t == 9:  ex["over"]  = c
                if t == 10: ex["under"] = c
                if ce:
                    odds["ou_line"] = p
                    if t == 9:  odds["ou_over"]  = c
                    if t == 10: odds["ou_under"] = c
            elif g == 2:
                ex = next((x for x in odds["all_hcap"] if x["line"] == p), None)
                if not ex:
                    ex = {"line": p, "h": None, "a": None}
                    odds["all_hcap"].append(ex)
                if t == 7: ex["h"] = c
                if t == 8: ex["a"] = c
                if ce:
                    odds["hcap_line"] = p
                    if t == 7: odds["hcap_h"] = c
                    if t == 8: odds["hcap_a"] = c

    return {
        "id":       ev.get("I"),
        "league":   ev.get("LE") or ev.get("L", "Unknown"),
        "home":     ev.get("O1E") or ev.get("O1", ""),
        "away":     ev.get("O2E") or ev.get("O2", ""),
        "status":   status,
        "score_h":  score_h,
        "score_a":  score_a,
        "start_ts": ev.get("S", 0),
        "sls":      sls,
        **odds,
    }

# ── RESULT DETECTION ──────────────────────────────────────────────────────────

def detect_and_record_results(current_events):
    """
    Two detection methods:
    1. Match was LIVE last poll with a score → now disappeared → record final score
    2. Match is in the feed with a completed status (CP=finished) → record it
    """
    current_ids = {e["id"] for e in current_events if e["id"]}

    # Method 1: was live, now gone → save last known score
    for mid, m in list(prev_live.items()):
        if mid not in current_ids:
            if m["score_h"] is not None and m["score_a"] is not None:
                engine.record(m["league"], m["home"], m["away"],
                              m["score_h"], m["score_a"])
                print(f"  📋 Result captured: {m['home']} {m['score_h']}-{m['score_a']} {m['away']}")
            del prev_live[mid]

    # Method 2: update live tracker with current scores
    for e in current_events:
        if e["status"] == "live" and e["id"]:
            prev_live[e["id"]] = e

# ── BUILD OUTPUT JSON ─────────────────────────────────────────────────────────

def build_output(events):
    """Build the full JSON output for the dashboard."""
    by_league = defaultdict(list)

    for e in events:
        if not e["home"] or not e["away"]: continue

        pred = engine.predict(
            e["league"], e["home"], e["away"],
            odds_h=e["h"], odds_d=e["d"], odds_a=e["a"],
            ou_line=e["ou_line"], ou_over=e["ou_over"], ou_under=e["ou_under"]
        )

        by_league[e["league"]].append({
            **e,
            **pred,
            "odds_h": e["h"], "odds_d": e["d"], "odds_a": e["a"],
        })

    # Sort each league: upcoming first, then by start time
    leagues_out = []
    for lg, matches in by_league.items():
        matches.sort(key=lambda m: (0 if m["status"] == "upcoming" else 1, m["start_ts"]))
        leagues_out.append({"league": lg, "matches": matches})
    leagues_out.sort(key=lambda b: b["league"])

    # Standings per league
    standings    = {}
    league_stats = {}
    for blk in leagues_out:
        lg = blk["league"]
        standings[lg]    = engine.standings(lg)
        league_stats[lg] = engine.elo_leaderboard(lg)

    stats = engine.global_stats()

    return {
        "mode":       "LIVE",
        "updated":    datetime.now().strftime("%H:%M:%S"),
        "total_hist": stats["total"],
        "stats":      stats,
        "leagues":    leagues_out,
        "standings":  standings,
        "elo":        league_stats,
        "model_info": {
            "algorithms":   ["Elo", "Poisson", "Form", "Odds-Implied"],
            "history_size": stats["total"],
        }
    }

# ── MAIN LOOP ─────────────────────────────────────────────────────────────────

def run_live(args):
    print("[oracle] Starting — pre-game odds + auto result detection")
    init_session()
    while True:
        ts = datetime.now().strftime("%H:%M:%S")
        try:
            raw    = fetch_upcoming()
            events = [parse_event(e) for e in raw]
            detect_and_record_results(events)

            # Only show upcoming matches on dashboard
            upcoming = [e for e in events if e["status"] == "upcoming"]
            output   = build_output(upcoming)

            with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
                json.dump(output, f, ensure_ascii=False, indent=2)

            print(f"[{ts}] {len(upcoming)} upcoming | "
                  f"{len(events)-len(upcoming)} live | "
                  f"history={output['total_hist']}")

            if args.once: break
        except KeyboardInterrupt:
            print("\n[oracle] Stopped."); break
        except Exception as e:
            print(f"[{ts}] Error: {e}")
        time.sleep(POLL_INTERVAL)

# ── DEMO ──────────────────────────────────────────────────────────────────────

def run_demo(args):
    print("[oracle] Demo mode")
    leagues_demo = [
        ("FC 24. 4x4. England Championship",
         [("Aston Villa","Chelsea"),("Burnley","Wolves"),
          ("Crystal Palace","Arsenal"),("Brighton","Newcastle"),
          ("Liverpool","Man Utd")]),
        ("FC 25. 5x5 Rush. Superleague",
         [("Barcelona","Atletico Madrid"),("Man City","Milano"),
          ("Porto","AS Monaco"),("Bayern","Juventus")]),
        ("FC 24. 4x4. Champions League",
         [("Real Madrid","PSG"),("Dortmund","Inter Milan")]),
    ]

    # Seed history
    for lg, pairs in leagues_demo:
        for h, a in pairs:
            for _ in range(random.randint(12, 30)):
                engine.record(lg, h, a,
                              random.randint(0, 7), random.randint(0, 7),
                              int(time.time()) - random.randint(600, 86400*14))

    while True:
        ts = datetime.now().strftime("%H:%M:%S")
        events = []
        for lg, pairs in leagues_demo:
            for i, (h, a) in enumerate(pairs):
                ho = round(random.uniform(1.3, 3.5), 3)
                dr = round(random.uniform(3.5, 8.0), 3)
                ao = round(random.uniform(1.3, 3.5), 3)
                ou = random.choice([11.5, 12.5, 13.5, 14.5])
                events.append({
                    "id":        abs(hash(h+a)) % 999999,
                    "league":    lg,
                    "home":      h,
                    "away":      a,
                    "status":    "upcoming",
                    "score_h":   None,
                    "score_a":   None,
                    "start_ts":  int(time.time()) + i*600,
                    "sls":       f"Starting in {(i+1)*10} minutes",
                    "h":         ho,
                    "d":         dr,
                    "a":         ao,
                    "ou_line":   ou,
                    "ou_over":   round(random.uniform(1.6, 2.2), 3),
                    "ou_under":  round(random.uniform(1.6, 2.2), 3),
                    "hcap_line": random.choice([-1.5, -2.5, 1.5, 2.5]),
                    "hcap_h":    round(random.uniform(1.5, 2.5), 3),
                    "hcap_a":    round(random.uniform(1.5, 2.5), 3),
                    "all_ou":    [],
                    "all_hcap":  [],
                })

        output = build_output(events)
        output["mode"] = "DEMO"
        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2)
        print(f"[{ts}] Demo | {len(events)} upcoming | history={output['total_hist']}")
        if args.once: break
        time.sleep(POLL_INTERVAL)

# ── ENTRY ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    if args.demo: run_demo(args)
    else:         run_live(args)
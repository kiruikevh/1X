#!/usr/bin/env python3
"""
FIFA Oracle — Prediction Engine
================================
engine.py — imported by the scraper and server

Algorithms:
  1. Elo ratings        — tracks team strength, updates after every result
  2. Poisson goals      — attack/defence ratings → expected goals → score probs
  3. Form decay         — last 8 results, exponential decay (newest = 4x weight)
  4. Odds-implied       — strips bookmaker margin → clean market probability
  5. Blend              — weighted mix, model weight grows with data volume
  6. Goal lines         — O/U 15 and O/U 25 explicit probability + suggestion
"""

import math, json, os
from collections import defaultdict
from datetime import datetime

# ── ELO CONFIG ────────────────────────────────────────────────────────────────
ELO_BASE   = 1500
ELO_K      = 32       # how fast ratings update
ELO_HOME   = 40       # home advantage in Elo points (esports: smaller than real football)
DRAW_BAND  = 0.08     # ±8% probability band where draw is possible

# ── POISSON CONFIG ────────────────────────────────────────────────────────────
LEAGUE_AVG_GOALS = 13.0   # FIFA esports avg goals per match (will self-calibrate)

# ── FORM CONFIG ───────────────────────────────────────────────────────────────
FORM_N       = 8
FORM_WEIGHTS = [1, 1.3, 1.7, 2.2, 2.8, 3.5, 4.2, 5.0]  # oldest → newest

# ── MODEL BLEND WEIGHTS ───────────────────────────────────────────────────────
# These are base weights — model weight increases as data grows
W_ELO    = 0.30
W_FORM   = 0.25
W_GOALS  = 0.20
W_ODDS   = 0.25   # market signal always matters

MIN_GAMES_FULL_MODEL = 15  # games needed for full model weight

# ── GOAL LINE CONFIG ──────────────────────────────────────────────────────────
GOAL_LINES          = [8.5, 9.5, 10.5, 11.5, 12.5, 13.5, 14.5, 15.5, 16.5,
                       17.5, 18.5, 19.5, 20.5, 21.5, 22.5, 23.5, 24.5, 25.5]
KEY_LINES           = [15, 25]          # whole-number lines for headline suggestion
SUGGESTION_THRESHOLD = 0.60             # 60%+ → STRONG, 50-60% → LEAN, else → EVEN


def _goal_line_label(p_over: float) -> str:
    """Convert over-probability to a human-readable suggestion label."""
    if p_over >= SUGGESTION_THRESHOLD:
        return "OVER (STRONG)"
    if p_over >= 0.50:
        return "OVER (LEAN)"
    if p_over <= 1 - SUGGESTION_THRESHOLD:
        return "UNDER (STRONG)"
    if p_over <= 0.50:
        return "UNDER (LEAN)"
    return "EVEN"


class PredictionEngine:
    def __init__(self, history_file="oracle_history.json"):
        self.history_file = history_file
        # league → list of {home, away, sh, sa, ts}
        self.results: dict[str, list] = defaultdict(list)
        # league → team → elo rating
        self.elo: dict[str, dict] = defaultdict(lambda: defaultdict(lambda: ELO_BASE))
        # league → team → {attack, defence} strength
        self.strength: dict[str, dict] = defaultdict(dict)
        self._load()

    # ── PERSISTENCE ──────────────────────────────────────────────────────────

    def _load(self):
        if os.path.exists(self.history_file):
            try:
                with open(self.history_file, encoding="utf-8") as f:
                    raw = json.load(f)
                for lg, matches in raw.items():
                    self.results[lg] = matches
                self._rebuild_ratings()
                total = sum(len(v) for v in self.results.values())
                print(f"[engine] Loaded {total} results, rebuilt ratings")
            except Exception as e:
                print(f"[engine] Load error: {e}")

    def save(self):
        try:
            with open(self.history_file, "w", encoding="utf-8") as f:
                json.dump(dict(self.results), f, ensure_ascii=False)
        except Exception as e:
            print(f"[engine] Save error: {e}")

    def _rebuild_ratings(self):
        """Replay all history to rebuild Elo + strength ratings."""
        self.elo      = defaultdict(lambda: defaultdict(lambda: ELO_BASE))
        self.strength = defaultdict(dict)
        for lg, matches in self.results.items():
            for m in sorted(matches, key=lambda x: x["ts"]):
                self._update_elo(lg, m["home"], m["away"], m["sh"], m["sa"])
        self._calc_strength()

    def _update_elo(self, league, home, away, sh, sa):
        """Update Elo ratings after a result."""
        er_h = self.elo[league][home]
        er_a = self.elo[league][away]
        exp_h = 1 / (1 + 10 ** ((er_a - er_h - ELO_HOME) / 400))
        exp_a = 1 - exp_h
        if sh > sa:   act_h, act_a = 1.0, 0.0
        elif sh < sa: act_h, act_a = 0.0, 1.0
        else:         act_h, act_a = 0.5, 0.5
        margin = abs(sh - sa)
        k_mult = 1 + math.log1p(margin) * 0.3
        self.elo[league][home] = er_h + ELO_K * k_mult * (act_h - exp_h)
        self.elo[league][away] = er_a + ELO_K * k_mult * (act_a - exp_a)

    def _calc_strength(self):
        """Calculate attack/defence strength per team per league (for Poisson)."""
        for lg, matches in self.results.items():
            if len(matches) < 5:
                continue
            total_h = sum(m["sh"] for m in matches)
            total_a = sum(m["sa"] for m in matches)
            n       = len(matches)
            avg_h   = total_h / n
            avg_a   = total_a / n

            team_stats = defaultdict(lambda: {"hg":0,"hc":0,"hp":0,"ag":0,"ac":0,"ap":0})
            for m in matches:
                h, a = m["home"], m["away"]
                team_stats[h]["hg"] += m["sh"]; team_stats[h]["hc"] += m["sa"]; team_stats[h]["hp"] += 1
                team_stats[a]["ag"] += m["sa"]; team_stats[a]["ac"] += m["sh"]; team_stats[a]["ap"] += 1

            for team, s in team_stats.items():
                att_h = (s["hg"] / s["hp"] / avg_h) if s["hp"] and avg_h else 1.0
                def_h = (s["hc"] / s["hp"] / avg_a) if s["hp"] and avg_a else 1.0
                att_a = (s["ag"] / s["ap"] / avg_a) if s["ap"] and avg_a else 1.0
                def_a = (s["ac"] / s["ap"] / avg_h) if s["ap"] and avg_h else 1.0
                self.strength[lg][team] = {
                    "att_h": round(att_h, 4), "def_h": round(def_h, 4),
                    "att_a": round(att_a, 4), "def_a": round(def_a, 4),
                    "avg_h": round(avg_h, 2), "avg_a": round(avg_a, 2),
                }

    # ── RECORD RESULT ─────────────────────────────────────────────────────────

    def record(self, league, home, away, sh, sa, ts=None):
        """Add a completed result and update ratings."""
        ts = ts or int(datetime.now().timestamp())
        for e in self.results[league][-30:]:
            if e["home"] == home and e["away"] == away and abs(e["ts"] - ts) < 300:
                return False
        self.results[league].append({"home":home,"away":away,"sh":int(sh),"sa":int(sa),"ts":ts})
        self.results[league] = self.results[league][-500:]
        self._update_elo(league, home, away, sh, sa)
        self._calc_strength()
        self.save()
        print(f"  ✓ [{league}] {home} {sh}-{sa} {away}")
        return True

    # ── ELO PROBABILITY ───────────────────────────────────────────────────────

    def elo_probs(self, league, home, away):
        er_h = self.elo[league].get(home, ELO_BASE)
        er_a = self.elo[league].get(away, ELO_BASE)
        p_home = 1 / (1 + 10 ** ((er_a - er_h - ELO_HOME) / 400))
        p_away = 1 - p_home
        draw_base = DRAW_BAND * 2
        draw_prob = draw_base * (1 - abs(p_home - p_away) / max(p_home, p_away))
        draw_prob = max(0.05, min(0.25, draw_prob))
        ph = p_home * (1 - draw_prob)
        pa = p_away * (1 - draw_prob)
        pd = draw_prob
        return ph, pd, pa

    # ── POISSON GOAL PROBABILITIES ────────────────────────────────────────────

    def _poisson_pmf(self, lam, k):
        if lam <= 0: return 0
        return math.exp(-lam) * (lam ** k) / math.factorial(min(k, 20))

    def poisson_probs(self, league, home, away, max_goals=30):
        """
        Expected goals → score probability matrix → win/draw/loss + O/U probs.
        Includes explicit O15 and O25 whole-number line probabilities.
        Returns dict with ph, pd, pa, exp_h, exp_a, score_probs, ou_probs,
                         goal_lines (all half-lines), o15, o25
        """
        lg_str   = self.strength.get(league, {})
        home_str = lg_str.get(home, {})
        away_str = lg_str.get(away, {})

        if home_str and away_str:
            avg_h = home_str["avg_h"]
            avg_a = home_str["avg_a"]
            exp_h = avg_h * home_str.get("att_h", 1) * away_str.get("def_a", 1)
            exp_a = avg_a * away_str.get("att_a", 1) * home_str.get("def_h", 1)
        else:
            exp_h = LEAGUE_AVG_GOALS / 2 * 1.05
            exp_a = LEAGUE_AVG_GOALS / 2 * 0.95
        exp_h = max(0.5, min(exp_h, max_goals - 1))
        exp_a = max(0.5, min(exp_a, max_goals - 1))

        score_probs = {}
        ph = pd = pa = 0.0
        # total goals → cumulative probability mass
        total_goals_prob: dict[int, float] = defaultdict(float)

        for g_h in range(max_goals + 1):
            p_gh = self._poisson_pmf(exp_h, g_h)
            if p_gh < 1e-7: continue
            for g_a in range(max_goals + 1):
                p_ga = self._poisson_pmf(exp_a, g_a)
                if p_ga < 1e-7: continue
                p = p_gh * p_ga
                score_probs[f"{g_h}-{g_a}"] = round(p, 6)
                total = g_h + g_a
                total_goals_prob[total] += p
                if g_h > g_a:   ph += p
                elif g_h < g_a: pa += p
                else:           pd += p

        top_scores = sorted(score_probs.items(), key=lambda x: -x[1])[:5]

        # ── Half-point O/U lines (standard) ──────────────────────────────────
        ou_lines = {}
        for line in GOAL_LINES:
            p_over  = sum(p for g, p in total_goals_prob.items() if g >  line)
            p_under = sum(p for g, p in total_goals_prob.items() if g <= line)
            ou_lines[line] = {"over": round(p_over, 4), "under": round(p_under, 4)}

        # ── Whole-number key lines: O15 and O25 ──────────────────────────────
        def _key_line(n: int) -> dict:
            """
            P(total > n) vs P(total <= n).
            Uses the half-line at n+0.5 to avoid push scenarios.
            """
            p_over  = sum(p for g, p in total_goals_prob.items() if g > n)
            p_under = sum(p for g, p in total_goals_prob.items() if g <= n)
            label   = _goal_line_label(p_over)
            return {
                "over":        round(p_over,  4),
                "under":       round(p_under, 4),
                "over_pct":    round(p_over  * 100, 1),
                "under_pct":   round(p_under * 100, 1),
                "suggestion":  label,
                "strong":      abs(p_over - 0.5) >= (SUGGESTION_THRESHOLD - 0.5),
            }

        o15 = _key_line(15)
        o25 = _key_line(25)

        return {
            "ph": ph, "pd": pd, "pa": pa,
            "exp_h": round(exp_h, 2),
            "exp_a": round(exp_a, 2),
            "top_scores": top_scores,
            "ou_lines":   ou_lines,
            "o15":        o15,
            "o25":        o25,
        }

    # ── FORM PROBABILITY ──────────────────────────────────────────────────────

    def form_probs(self, league, home, away):
        def get_form(team):
            results = []
            for m in reversed(self.results.get(league, [])):
                if m["home"] == team:
                    results.append(("W" if m["sh"]>m["sa"] else "D" if m["sh"]==m["sa"] else "L", "home"))
                elif m["away"] == team:
                    results.append(("W" if m["sa"]>m["sh"] else "D" if m["sa"]==m["sh"] else "L", "away"))
                if len(results) >= FORM_N: break
            return list(reversed(results))

        hform = get_form(home)
        aform = get_form(away)

        def weighted_score(form):
            if not form: return {"w": 0, "d": 0, "l": 0, "n": 0}
            weights = FORM_WEIGHTS[-len(form):]
            total_w = sum(weights)
            w_pts = sum(weights[i] * (1 if r[0]=="W" else 0.5 if r[0]=="D" else 0)
                        for i, r in enumerate(form))
            raw = w_pts / total_w
            return {"w": raw, "d": 0.5 - abs(raw - 0.5), "l": 1 - raw, "n": len(form)}

        hs  = weighted_score(hform)
        as_ = weighted_score(aform)

        if hs["n"] < 3 or as_["n"] < 3:
            return None, None, None, hform, aform

        raw_ph = hs["w"]
        raw_pa = as_["w"]
        raw_pd = (hs["d"] + as_["d"]) / 2
        total  = raw_ph + raw_pa + raw_pd
        ph = raw_ph / total if total else 0.35
        pd = raw_pd / total if total else 0.20
        pa = raw_pa / total if total else 0.45
        return ph, pd, pa, hform, aform

    # ── ODDS-IMPLIED PROBABILITY ──────────────────────────────────────────────

    def odds_probs(self, odds_h, odds_d, odds_a):
        if not odds_h or not odds_d or not odds_a:
            return None, None, None
        r_h = 1 / odds_h; r_d = 1 / odds_d; r_a = 1 / odds_a
        margin = r_h + r_d + r_a
        if margin <= 0: return None, None, None
        return r_h / margin, r_d / margin, r_a / margin

    # ── MASTER PREDICT ────────────────────────────────────────────────────────

    def predict(self, league, home, away, odds_h=None, odds_d=None, odds_a=None,
                ou_line=None, ou_over=None, ou_under=None):
        n_home = sum(1 for m in self.results.get(league,[])
                     if m["home"]==home or m["away"]==home)
        n_away = sum(1 for m in self.results.get(league,[])
                     if m["home"]==away or m["away"]==away)
        n_min  = min(n_home, n_away)

        elo_h,  elo_d,  elo_a  = self.elo_probs(league, home, away)
        pois                   = self.poisson_probs(league, home, away)
        pois_h, pois_d, pois_a = pois["ph"], pois["pd"], pois["pa"]
        form_h, form_d, form_a, hform, aform = self.form_probs(league, home, away)
        imp_h,  imp_d,  imp_a  = self.odds_probs(odds_h, odds_d, odds_a)

        data_factor = min(1.0, n_min / MIN_GAMES_FULL_MODEL)
        w_elo   = W_ELO
        w_form  = W_FORM  * data_factor
        w_goals = W_GOALS * data_factor
        w_odds  = W_ODDS  + (W_FORM + W_GOALS) * (1 - data_factor)

        if imp_h is None:
            w_elo  += w_odds * 0.5
            w_goals += w_odds * 0.3
            w_form  += w_odds * 0.2
            w_odds   = 0
        if form_h is None:
            w_elo   += w_form * 0.6
            w_goals += w_form * 0.4
            w_form   = 0

        total_w = w_elo + w_form + w_goals + w_odds
        if total_w == 0: total_w = 1
        w_elo /= total_w; w_form /= total_w
        w_goals /= total_w; w_odds /= total_w

        def blend(h, d, a):
            bh = (w_elo   * elo_h   +
                  w_form  * (form_h or elo_h) +
                  w_goals * pois_h  +
                  w_odds  * (imp_h  or elo_h))
            bd = (w_elo   * elo_d   +
                  w_form  * (form_d or elo_d) +
                  w_goals * pois_d  +
                  w_odds  * (imp_d  or elo_d))
            ba = (w_elo   * elo_a   +
                  w_form  * (form_a or elo_a) +
                  w_goals * pois_a  +
                  w_odds  * (imp_a  or elo_a))
            t = bh + bd + ba
            return bh/t, bd/t, ba/t

        ph, pd, pa = blend(elo_h, elo_d, elo_a)
        ph = round(ph * 100, 1)
        pd = round(pd * 100, 1)
        pa = round(100 - ph - pd, 1)

        if ph >= pa and ph >= pd:   outcome, conf = "Home Win",  ph
        elif pa >= ph and pa >= pd: outcome, conf = "Away Win",  pa
        else:                       outcome, conf = "Draw",      pd

        spread = max(ph, pa) - min(ph, pa)
        if n_min >= 10 and spread >= 15: conf_level = "HIGH"
        elif n_min >= 5  and spread >= 8: conf_level = "MED"
        else:                             conf_level = "LOW"

        ou_pred    = self._ou_prediction(pois, ou_line, ou_over, ou_under)
        value_bets = self._find_value(ph, pd, pa, odds_h, odds_d, odds_a,
                                      pois["ou_lines"], ou_line, ou_over, ou_under)

        top_score = pois["top_scores"][0][0] if pois["top_scores"] else "?"
        exp_total = pois["exp_h"] + pois["exp_a"]

        elo_h_rat = round(self.elo[league].get(home, ELO_BASE))
        elo_a_rat = round(self.elo[league].get(away, ELO_BASE))

        models = {
            "elo":   {"h": round(elo_h*100,1),  "d": round(elo_d*100,1),  "a": round(elo_a*100,1)},
            "form":  {"h": round((form_h or 0)*100,1), "d": round((form_d or 0)*100,1), "a": round((form_a or 0)*100,1)},
            "goals": {"h": round(pois_h*100,1), "d": round(pois_d*100,1), "a": round(pois_a*100,1)},
            "odds":  {"h": round((imp_h or 0)*100,1), "d": round((imp_d or 0)*100,1), "a": round((imp_a or 0)*100,1)},
        }
        weights_used = {"elo": round(w_elo,3), "form": round(w_form,3),
                        "goals": round(w_goals,3), "odds": round(w_odds,3)}

        return {
            "ph": ph, "pd": pd, "pa": pa,
            "outcome": outcome,
            "conf": round(conf, 1),
            "conf_level": conf_level,
            "home_form": [r[0] for r in hform] if hform else [],
            "away_form": [r[0] for r in aform] if aform else [],
            "home_games": n_home,
            "away_games": n_away,
            "elo_home": elo_h_rat,
            "elo_away": elo_a_rat,
            "exp_goals_h": pois["exp_h"],
            "exp_goals_a": pois["exp_a"],
            "exp_total": round(exp_total, 1),
            "top_score": top_score,
            "top_scores": pois["top_scores"][:5],
            "ou_lines": pois["ou_lines"],
            "ou_pred": ou_pred,
            # ── NEW: Key goal-line predictions ──────────────────────────────
            "o15": pois["o15"],
            "o25": pois["o25"],
            # ────────────────────────────────────────────────────────────────
            "value_bets": value_bets,
            "models": models,
            "weights": weights_used,
        }

    def _ou_prediction(self, pois, ou_line, ou_over, ou_under):
        if not pois["ou_lines"]: return None
        best_line = None
        best_edge = 0

        if ou_line and ou_over and ou_under:
            ou_l = pois["ou_lines"].get(float(ou_line), {})
            if ou_l:
                imp_over  = 1 / ou_over  if ou_over  > 1 else 0
                imp_under = 1 / ou_under if ou_under > 1 else 0
                edge_over  = ou_l["over"]  - imp_over
                edge_under = ou_l["under"] - imp_under
                if edge_over > best_edge:
                    best_edge = edge_over
                    best_line = {"line": ou_line, "side": "Over",
                                 "model_prob": round(ou_l["over"]*100,1),
                                 "odd": ou_over, "edge": round(edge_over*100,1)}
                if edge_under > best_edge:
                    best_edge = edge_under
                    best_line = {"line": ou_line, "side": "Under",
                                 "model_prob": round(ou_l["under"]*100,1),
                                 "odd": ou_under, "edge": round(edge_under*100,1)}

        if not best_line:
            exp_t   = pois["exp_h"] + pois["exp_a"]
            closest = min(pois["ou_lines"].keys(), key=lambda x: abs(x - exp_t))
            ou_l    = pois["ou_lines"][closest]
            side    = "Over" if ou_l["over"] >= ou_l["under"] else "Under"
            prob    = ou_l["over"] if side == "Over" else ou_l["under"]
            best_line = {"line": closest, "side": side,
                         "model_prob": round(prob*100,1), "odd": None, "edge": None}
        return best_line

    def _find_value(self, ph, pd, pa, odds_h, odds_d, odds_a, ou_lines, ou_line, ou_over, ou_under):
        VALUE_THRESHOLD = 0.04
        bets = []
        for label, prob_pct, odd in [
            ("Home Win", ph, odds_h),
            ("Draw",     pd, odds_d),
            ("Away Win", pa, odds_a),
        ]:
            if not odd or odd <= 1: continue
            implied = 100 / odd
            edge    = prob_pct - implied
            if edge >= VALUE_THRESHOLD * 100:
                bets.append({
                    "type": "1X2", "label": label,
                    "odd": odd, "prob": prob_pct,
                    "implied": round(implied, 1),
                    "edge": round(edge, 1),
                    "tag": "VALUE",
                    "ev": round((prob_pct/100 * odd) - 1, 3),
                })

        if ou_line and ou_over and ou_under:
            ou_l = ou_lines.get(float(ou_line), {})
            if ou_l:
                for side, odd, prob_key in [("Over", ou_over, "over"), ("Under", ou_under, "under")]:
                    if not odd or odd <= 1: continue
                    implied = 100 / odd
                    model_p = ou_l[prob_key] * 100
                    edge    = model_p - implied
                    if edge >= VALUE_THRESHOLD * 100:
                        bets.append({
                            "type": "O/U",
                            "label": f"{side} {ou_line}",
                            "odd": odd, "prob": round(model_p,1),
                            "implied": round(implied,1),
                            "edge": round(edge,1),
                            "tag": "VALUE",
                            "ev": round((model_p/100 * odd) - 1, 3),
                        })

        bets.sort(key=lambda b: -b["edge"])
        return bets[:4]

    # ── STANDINGS / FORM TABLE ────────────────────────────────────────────────

    def standings(self, league):
        tbl = defaultdict(lambda: {"p":0,"w":0,"d":0,"l":0,"gf":0,"ga":0,"pts":0,"recent":[]})
        for m in self.results.get(league, []):
            h, a, sh, sa = m["home"], m["away"], m["sh"], m["sa"]
            tbl[h]["p"]+=1; tbl[h]["gf"]+=sh; tbl[h]["ga"]+=sa
            tbl[a]["p"]+=1; tbl[a]["gf"]+=sa; tbl[a]["ga"]+=sh
            if sh > sa:
                tbl[h]["w"]+=1; tbl[h]["pts"]+=3; tbl[h]["recent"].append("W")
                tbl[a]["l"]+=1; tbl[a]["recent"].append("L")
            elif sh < sa:
                tbl[a]["w"]+=1; tbl[a]["pts"]+=3; tbl[a]["recent"].append("W")
                tbl[h]["l"]+=1; tbl[h]["recent"].append("L")
            else:
                tbl[h]["d"]+=1; tbl[h]["pts"]+=1; tbl[h]["recent"].append("D")
                tbl[a]["d"]+=1; tbl[a]["pts"]+=1; tbl[a]["recent"].append("D")
        rows = []
        for team, s in tbl.items():
            elo_r = round(self.elo[league].get(team, ELO_BASE))
            rows.append({
                "team": team, "elo": elo_r,
                "form": s["recent"][-5:],
                **{k:v for k,v in s.items() if k != "recent"}
            })
        rows.sort(key=lambda r: (-r["pts"], -(r["gf"]-r["ga"]), -r["gf"]))
        return rows

    def elo_leaderboard(self, league):
        elos = self.elo.get(league, {})
        return sorted(
            [{"team": t, "elo": round(r)} for t, r in elos.items()],
            key=lambda x: -x["elo"]
        )

    def global_stats(self):
        hw=dr=aw=total=goals=0
        for hist in self.results.values():
            for m in hist:
                total+=1; goals+=m["sh"]+m["sa"]
                if m["sh"]>m["sa"]: hw+=1
                elif m["sh"]==m["sa"]: dr+=1
                else: aw+=1
        return {
            "total": total,
            "home_wins": hw, "draws": dr, "away_wins": aw,
            "avg_goals": round(goals/total, 2) if total else 0,
            "hw_pct": round(hw/total*100,1) if total else 0,
            "dr_pct": round(dr/total*100,1) if total else 0,
            "aw_pct": round(aw/total*100,1) if total else 0,
        }
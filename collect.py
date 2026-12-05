"""
collect.py - Collect Clash Royale battles and players from the official API.

Run this on YOUR computer. API keys are locked to the IP address you
created them for, so it will not work anywhere else.

Before running, give the script your key (never put it in the code).
Easiest: make a file named .env in this folder containing one line:
    CR_API_KEY=paste-your-key-here
Or set an environment variable in your terminal:
    macOS/Linux:   export CR_API_KEY="paste-your-key-here"
    Windows (PS):  $env:CR_API_KEY="paste-your-key-here"
See README.md for the full steps.

Then:
    python collect.py --battles 20000

What it does
  1. Downloads the card list (to get each card's elixir cost and rarity).
  2. Finds seed clans in many countries by searching common clan names,
     so players come from many trophy levels, not only the top 1%.
  3. For each player: saves their profile and their last ~25 battles.
  4. Adds the opponents it meets to the queue (a "snowball" crawl) until it
     has as many battles as you asked for.

Output (in this folder, next to readme.qmd):
  cards.csv     one row per card
  players.csv   one row per player profile
  battles.csv   one row per battle (duplicates removed)

You can stop it with Ctrl+C and run it again later: it resumes, and new
battles are appended. Running it on several days gives you data over time.
"""

import argparse
import csv
import os
import random
import sys
import time
from collections import deque
from urllib.parse import quote

import requests

try:  # reads CR_API_KEY from a .env file next to this script, if there is one
    from dotenv import load_dotenv
    try:
        _here = os.path.dirname(os.path.abspath(__file__))
    except NameError:          # code pasted into a Jupyter cell
        _here = os.getcwd()
    load_dotenv(os.path.join(_here, ".env"))
except ImportError:
    pass

API = "https://api.clashroyale.com/v1"
DATA_DIR = "."  # CSVs go next to readme.qmd
CLAN_NAME_SEEDS = ["the", "war", "king", "pro", "team", "elite", "legend",
                   "royal", "army", "clash", "family", "dragon", "dark", "fire"]


# ---------------------------------------------------------------- API helper
class ClashAPI:
    def __init__(self, key, delay=0.12):
        self.s = requests.Session()
        self.s.headers.update({"Authorization": f"Bearer {key}",
                               "Accept": "application/json"})
        self.delay = delay  # pause between calls so we stay under rate limits

    def get(self, path, params=None):
        url = API + path
        for attempt in range(5):
            time.sleep(self.delay)
            try:
                r = self.s.get(url, params=params, timeout=20)
            except requests.RequestException as e:
                print(f"  network error ({e}); retrying")
                time.sleep(2 ** attempt)
                continue
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
            if r.status_code == 403:
                sys.exit("403 Forbidden: your key is wrong or was made for a "
                         "different IP address. Create a key for your current "
                         "IP at developer.clashroyale.com.\n" + r.text[:300])
            if r.status_code in (429, 503):
                wait = 2 ** attempt
                print(f"  rate limited / busy ({r.status_code}); waiting {wait}s")
                time.sleep(wait)
                continue
            print(f"  HTTP {r.status_code} on {path}: {r.text[:200]}")
            return None
        return None


def tag_path(tag):
    """Player and clan tags start with '#', which must be URL-encoded."""
    return quote(tag if tag.startswith("#") else "#" + tag, safe="")


# ---------------------------------------------------------------- CSV helpers
BATTLE_FIELDS = [
    "battle_id", "battle_time", "type", "game_mode", "arena",
    "p_tag", "p_trophies", "p_crowns", "p_deck", "p_avg_elixir",
    "p_avg_level_gap", "p_clan", "p_country",
    "o_tag", "o_trophies", "o_crowns", "o_deck", "o_avg_elixir",
    "o_avg_level_gap", "o_clan",
    "p_won",
]
PLAYER_FIELDS = [
    "tag", "name", "exp_level", "trophies", "best_trophies", "wins", "losses",
    "battle_count", "three_crown_wins", "total_donations", "clan_tag",
    "clan_name", "role", "country", "fetched_at",
]
CARD_FIELDS = ["id", "name", "rarity", "elixir", "max_level"]


def open_writer(path, fields):
    new = not os.path.exists(path)
    f = open(path, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=fields)
    if new:
        w.writeheader()
    return f, w


def read_column(path, column):
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as f:
        return {row[column] for row in csv.DictReader(f)}


# ---------------------------------------------------------------- parsing
def deck_summary(cards, elixir_by_id):
    """Returns (deck string, average elixir, average levels below max)."""
    names, costs, gaps = [], [], []
    for c in cards:
        names.append(c["name"])
        cost = c.get("elixirCost", elixir_by_id.get(c.get("id")))
        if cost is not None:            # Mirror has no fixed cost
            costs.append(cost)
        if "level" in c and "maxLevel" in c:
            # Rarities use different level scales, so compare "levels below
            # max", which means the same thing for every rarity.
            gaps.append(c["maxLevel"] - c["level"])
    avg = lambda xs: round(sum(xs) / len(xs), 3) if xs else ""
    return "|".join(sorted(names)), avg(costs), avg(gaps)


def battle_row(b, elixir_by_id, country):
    if len(b.get("team", [])) != 1 or len(b.get("opponent", [])) != 1:
        return None  # skip 2v2 and odd modes; keep it 1v1
    p, o = b["team"][0], b["opponent"][0]
    if not p.get("cards") or not o.get("cards"):
        return None
    if p.get("crowns") == o.get("crowns"):
        return None  # draws have no winner
    p_deck, p_elx, p_gap = deck_summary(p["cards"], elixir_by_id)
    o_deck, o_elx, o_gap = deck_summary(o["cards"], elixir_by_id)
    # Same battle seen from both players' logs gets the same id.
    bid = b["battleTime"] + "_" + "_".join(sorted([p["tag"], o["tag"]]))
    return {
        "battle_id": bid,
        "battle_time": b["battleTime"],
        "type": b.get("type", ""),
        "game_mode": b.get("gameMode", {}).get("name", ""),
        "arena": b.get("arena", {}).get("name", ""),
        "p_tag": p["tag"], "p_trophies": p.get("startingTrophies", ""),
        "p_crowns": p.get("crowns", 0), "p_deck": p_deck,
        "p_avg_elixir": p_elx, "p_avg_level_gap": p_gap,
        "p_clan": p.get("clan", {}).get("tag", ""), "p_country": country,
        "o_tag": o["tag"], "o_trophies": o.get("startingTrophies", ""),
        "o_crowns": o.get("crowns", 0), "o_deck": o_deck,
        "o_avg_elixir": o_elx, "o_avg_level_gap": o_gap,
        "o_clan": o.get("clan", {}).get("tag", ""),
        "p_won": int(p.get("crowns", 0) > o.get("crowns", 0)),
    }


def player_row(pl, country):
    clan = pl.get("clan", {})
    return {
        "tag": pl["tag"], "name": pl.get("name", ""),
        "exp_level": pl.get("expLevel", ""), "trophies": pl.get("trophies", ""),
        "best_trophies": pl.get("bestTrophies", ""), "wins": pl.get("wins", ""),
        "losses": pl.get("losses", ""), "battle_count": pl.get("battleCount", ""),
        "three_crown_wins": pl.get("threeCrownWins", ""),
        "total_donations": pl.get("totalDonations", ""),
        "clan_tag": clan.get("tag", ""), "clan_name": clan.get("name", ""),
        "role": pl.get("role", ""), "country": country,
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


# ---------------------------------------------------------------- main crawl
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--battles", type=int, default=20000,
                    help="stop after this many new unique battles")
    ap.add_argument("--countries", type=int, default=25,
                    help="how many countries to take seed clans from")
    args, _ = ap.parse_known_args()  # ignores extra args Jupyter adds

    key = os.environ.get("CR_API_KEY")
    if not key:
        sys.exit("No API key found. Create a .env file in this folder with the line\n"
                 "CR_API_KEY=your-key  (see README.md, step 3).")
    api = ClashAPI(key)
    os.makedirs(DATA_DIR, exist_ok=True)
    random.seed(42)

    # 1. Cards -----------------------------------------------------------
    print("Downloading card list...")
    cards = api.get("/cards") or {}
    elixir_by_id = {}
    with open(os.path.join(DATA_DIR, "cards.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CARD_FIELDS)
        w.writeheader()
        for c in cards.get("items", []):
            elixir_by_id[c["id"]] = c.get("elixirCost")
            w.writerow({"id": c["id"], "name": c["name"],
                        "rarity": c.get("rarity", ""),
                        "elixir": c.get("elixirCost", ""),
                        "max_level": c.get("maxLevel", "")})
    print(f"  {len(elixir_by_id)} cards")

    # 2. Seed players from clans in many countries ----------------------
    print("Finding seed clans...")
    locs = api.get("/locations") or {}
    countries = [l for l in locs.get("items", []) if l.get("isCountry")]
    random.shuffle(countries)
    queue = deque()  # (player tag, country name)
    for loc in countries[: args.countries]:
        for name in random.sample(CLAN_NAME_SEEDS, 2):
            res = api.get("/clans", {"name": name, "locationId": loc["id"],
                                     "minMembers": 20, "limit": 5}) or {}
            for clan in res.get("items", []):
                members = api.get(f"/clans/{tag_path(clan['tag'])}/members") or {}
                for m in members.get("items", [])[:10]:
                    queue.append((m["tag"], loc["name"]))
        print(f"  {loc['name']}: queue now {len(queue)} players")

    # 3. Crawl players and their battle logs ----------------------------
    players_path = os.path.join(DATA_DIR, "players.csv")
    battles_path = os.path.join(DATA_DIR, "battles.csv")
    done_players = read_column(players_path, "tag")
    seen_battles = read_column(battles_path, "battle_id")
    pf, pw = open_writer(players_path, PLAYER_FIELDS)
    bf, bw = open_writer(battles_path, BATTLE_FIELDS)
    # On a re-run, also revisit opponents found last time.
    if os.path.exists(battles_path):
        with open(battles_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["o_tag"] not in done_players:
                    queue.append((row["o_tag"], ""))
    queued = {t for t, _ in queue}
    new_battles = 0

    try:
        while queue and new_battles < args.battles:
            tag, country = queue.popleft()
            if tag in done_players:
                continue
            profile = api.get(f"/players/{tag_path(tag)}")
            if not profile:
                continue
            pw.writerow(player_row(profile, country))
            done_players.add(tag)

            log = api.get(f"/players/{tag_path(tag)}/battlelog") or []
            for b in log:
                row = battle_row(b, elixir_by_id, country)
                if not row or row["battle_id"] in seen_battles:
                    continue
                bw.writerow(row)
                seen_battles.add(row["battle_id"])
                new_battles += 1
                # Snowball: opponents become future players to visit.
                opp = row["o_tag"]
                if opp not in queued and opp not in done_players:
                    queue.append((opp, ""))  # country unknown for opponents
                    queued.add(opp)
            if len(done_players) % 25 == 0:
                pf.flush(); bf.flush()
                print(f"  players {len(done_players):>6}  new battles "
                      f"{new_battles:>6}  queue {len(queue)}")
    except KeyboardInterrupt:
        print("\nStopped by you. Everything so far is saved.")
    finally:
        pf.close(); bf.close()

    print(f"Done: {new_battles} new battles this run, "
          f"{len(seen_battles)} total, {len(done_players)} players.")


if __name__ == "__main__":
    main()

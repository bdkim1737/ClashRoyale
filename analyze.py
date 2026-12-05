"""
analyze.py - Does deck elixir cost or card level predict who wins?

Reads data/battles.csv (made by collect.py) and writes:
  output/results.txt              correlations and regression results
  output/1_winrate_by_elixir.png
  output/2_winrate_by_level_advantage.png
  output/3_winrate_by_elixir_difference.png
  output/4_card_winrates.png
  output/5_elixir_by_trophies.png
  output/6_trends_over_time.png

Run:  python analyze.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

DATA = "data/battles.csv"
OUT = "output"
# Normal 1v1 ranked/ladder battles. Challenges and events use fixed levels
# or special rules, so they would blur the results.
KEEP_TYPES = {"PvP", "pathOfLegend"}
MIN_BIN = 100      # hide bins with fewer battles than this
MIN_CARD = 300     # only rank cards seen in at least this many decks

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 150, "font.size": 10, "axes.edgecolor": MUTED,
    "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True,
})

os.makedirs(OUT, exist_ok=True)
report = open(os.path.join(OUT, "results.txt"), "w", encoding="utf-8")


def say(*parts):
    line = " ".join(str(p) for p in parts)
    print(line)
    report.write(line + "\n")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight")
    plt.close(fig)
    say(f"  saved output/{name}")


def winrate_table(df, col, bins, labels=None):
    """Win rate, battle count and 95% confidence interval for each bin."""
    g = df.groupby(pd.cut(df[col], bins, labels=labels), observed=True)["won"]
    t = g.agg(["mean", "count"]).rename(columns={"mean": "win_rate", "count": "n"})
    t["ci"] = 1.96 * np.sqrt(t.win_rate * (1 - t.win_rate) / t.n)
    return t[t.n >= MIN_BIN]


def winrate_chart(t, title, xlabel, name):
    if t.empty:
        say(f"  (skipped {name}: no group has {MIN_BIN}+ battles yet)")
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = [str(i) for i in t.index]
    # Dots with 95% error bars (not bars), because the y-axis does not start at 0.
    ax.errorbar(x, t.win_rate * 100, yerr=t.ci * 100, fmt="o", color=BLUE,
                markersize=8, ecolor=BLUE, elinewidth=2, capsize=4,
                label="Win rate (95% confidence interval)")
    ax.axhline(50, color=MUTED, linestyle="--", linewidth=1, label="50% = coin flip")
    ax.legend(loc="best", frameon=False, fontsize=8)
    ax.set_ylim(max(0, (t.win_rate.min() - 0.1) * 100),
                min(100, (t.win_rate.max() + 0.1) * 100))
    ax.set_title(title, loc="left", color=TEXT, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Win rate (%)")
    for i, (wr, n) in enumerate(zip(t.win_rate, t.n)):
        ax.text(i, ax.get_ylim()[0], f"n={n:,}", ha="center", va="bottom",
                fontsize=7, color=MUTED)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    save(fig, name)


# ------------------------------------------------------------------ load data
raw = pd.read_csv(DATA)
say(f"Loaded {len(raw):,} battles")
b = raw[raw["type"].isin(KEEP_TYPES)].dropna(
    subset=["p_avg_elixir", "o_avg_elixir", "p_avg_level_gap", "o_avg_level_gap"]
).copy()
say(f"Kept {len(b):,} ladder / Path of Legends battles "
    f"({pd.concat([b.p_tag, b.o_tag]).nunique():,} different players)")
b["time"] = pd.to_datetime(b.battle_time, format="%Y%m%dT%H%M%S.%fZ", utc=True)

# Deck view: every battle has two decks, one winner and one loser, so we
# make one row per deck. Overall win rate is then exactly 50%, which removes
# the bias of only seeing battles from the players we chose to crawl.
side = lambda pre, won: pd.DataFrame({
    "elixir": b[f"{pre}_avg_elixir"],
    "level_gap": b[f"{pre}_avg_level_gap"],
    "trophies": b[f"{pre}_trophies"],
    "deck": b[f"{pre}_deck"],
    "time": b["time"],
    "won": won,
})
decks = pd.concat([side("p", b.p_won), side("o", 1 - b.p_won)], ignore_index=True)

# Battle view: differences between the two players. We randomly pick which
# player is "A" so the outcome is not tilted towards the player we crawled.
rng = np.random.default_rng(42)
flip = rng.random(len(b)) < 0.5
sign = np.where(flip, -1, 1)
battles = pd.DataFrame({
    # positive = player A's deck costs more
    "elixir_diff": sign * (b.p_avg_elixir - b.o_avg_elixir),
    # positive = player A's cards are higher level (fewer levels below max)
    "level_adv": sign * (b.o_avg_level_gap - b.p_avg_level_gap),
    "trophy_diff": sign * (pd.to_numeric(b.p_trophies, errors="coerce")
                           - pd.to_numeric(b.o_trophies, errors="coerce")),
    "won": np.where(flip, 1 - b.p_won, b.p_won),
})

# ------------------------------------------------------------- statistics
say("\n=== Correlations with winning (point-biserial r) ===")
for col, label in [("elixir", "deck avg elixir"), ("level_gap", "levels below max")]:
    r, p = stats.pointbiserialr(decks.won, decks[col])
    say(f"  {label:<22} r = {r:+.3f}   p = {p:.2g}   n = {len(decks):,} decks")
for col, label in [("elixir_diff", "elixir difference"), ("level_adv", "level advantage"),
                   ("trophy_diff", "trophy difference")]:
    d = battles.dropna(subset=[col])
    r, p = stats.pointbiserialr(d.won, d[col])
    say(f"  {label:<22} r = {r:+.3f}   p = {p:.2g}   n = {len(d):,} battles")

say("\n=== Logistic regression: chance of winning ===")
say("Each coefficient is the change in log-odds of winning for +1 unit,")
say("holding the other two constant. Odds ratio > 1 helps, < 1 hurts.")
d = battles.dropna()
model = smf.logit("won ~ elixir_diff + level_adv + trophy_diff", data=d).fit(disp=0)
say(model.summary2().tables[1].round(4).to_string())
say("\nOdds ratios:")
say(np.exp(model.params).round(3).to_string())
say(f"Pseudo R-squared: {model.prsquared:.4f}")

# ------------------------------------------------------------------- charts
say("\n=== Charts ===")
# 1. Deck cost vs win rate
bins = [0, 2.6, 3.0, 3.4, 3.8, 4.2, 4.6, 10]
labels = ["<2.6", "2.6-3.0", "3.0-3.4", "3.4-3.8", "3.8-4.2", "4.2-4.6", "4.6+"]
t = winrate_table(decks, "elixir", bins, labels)
say(t.round(3).to_string())
winrate_chart(t, "Win rate by deck average elixir cost",
              "Average elixir cost of the deck", "1_winrate_by_elixir.png")

# 2. Card level advantage vs win rate
bins = [-99, -1.5, -1.0, -0.5, -0.125, 0.125, 0.5, 1.0, 1.5, 99]
labels = ["< -1.5", "-1.5 to -1", "-1 to -0.5", "-0.5 to 0", "even",
          "0 to 0.5", "0.5 to 1", "1 to 1.5", "> 1.5"]
t = winrate_table(battles, "level_adv", bins, labels)
say(t.round(3).to_string())
winrate_chart(t, "Win rate by card level advantage",
              "Your average card level minus opponent's (levels)",
              "2_winrate_by_level_advantage.png")

# 3. Elixir difference vs win rate
bins = [-99, -1.5, -1.0, -0.5, -0.15, 0.15, 0.5, 1.0, 1.5, 99]
labels = ["< -1.5", "-1.5 to -1", "-1 to -0.5", "-0.5 to 0", "even",
          "0 to 0.5", "0.5 to 1", "1 to 1.5", "> 1.5"]
t = winrate_table(battles, "elixir_diff", bins, labels)
say(t.round(3).to_string())
winrate_chart(t, "Win rate when your deck costs more or less than your opponent's",
              "Your deck's avg elixir minus opponent's", "3_winrate_by_elixir_difference.png")

# 4. Individual cards: most and least successful
cards = decks.assign(card=decks.deck.str.split("|")).explode("card")
c = cards.groupby("card")["won"].agg(["mean", "count"])
c = c[c["count"] >= MIN_CARD].sort_values("mean")
if len(c) >= 2:
    show = pd.concat([c.head(10), c.tail(10)]).drop_duplicates()
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(show) + 1.2))
    colors = [ORANGE if v < 0.5 else BLUE for v in show["mean"]]
    ax.barh(show.index, (show["mean"] - 0.5) * 100, color=colors, height=0.7)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_title(f"Cards with the highest and lowest win rates "
                 f"(min {MIN_CARD:,} decks)", loc="left", color=TEXT, fontweight="bold")
    ax.set_xlabel("Win rate minus 50% (percentage points)")
    for y, (v, n) in enumerate(zip(show["mean"], show["count"])):
        ax.text((v - 0.5) * 100, y, f" {v:.1%} (n={n:,}) ", va="center",
                ha="left" if v >= 0.5 else "right", fontsize=7, color=TEXT)
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo * 1.6, hi * 1.6)  # room for the value labels
    ax.grid(axis="y", visible=False)
    save(fig, "4_card_winrates.png")
    say("Top 10 cards by win rate:\n" + c.tail(10)[::-1].round(3).to_string())

# 5. Do better players use cheaper or pricier decks?
decks["trophies"] = pd.to_numeric(decks.trophies, errors="coerce")
tb = decks.dropna(subset=["trophies"])
if len(tb):
    edges = np.arange(0, tb.trophies.max() + 1000, 1000)
    g = tb.groupby(pd.cut(tb.trophies, edges), observed=True)["elixir"].agg(["mean", "count"])
    g = g[g["count"] >= MIN_BIN]
    if len(g):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        x = [f"{int(i.left):,}-{int(i.right):,}" for i in g.index]
        ax.plot(x, g["mean"], color=BLUE, linewidth=2, marker="o", markersize=6)
        ax.set_title("Average deck elixir cost by trophy range", loc="left",
                     color=TEXT, fontweight="bold")
        ax.set_xlabel("Starting trophies")
        ax.set_ylabel("Average elixir cost")
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        save(fig, "5_elixir_by_trophies.png")
        r, p = stats.pearsonr(tb.trophies, tb.elixir)
        say(f"  trophies vs deck elixir: r = {r:+.3f}, p = {p:.2g}")

# 6. Trends over time (run collect.py on several days to make this richer)
decks["day"] = decks.time.dt.floor("D")
daily = decks.groupby("day").agg(elixir=("elixir", "mean"), n=("won", "size"))
daily = daily[daily.n >= MIN_BIN]
if len(daily) >= 2:
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    a1.plot(daily.index, daily.elixir, color=BLUE, linewidth=2, marker="o", markersize=5)
    a1.set_title("Average deck elixir cost per day", loc="left", color=TEXT,
                 fontweight="bold")
    a1.set_ylabel("Avg elixir")
    a2.bar(daily.index, daily.n, color=BLUE, width=0.7)
    a2.set_title("Decks collected per day", loc="left", color=TEXT, fontweight="bold")
    a2.set_ylabel("Decks")
    fig.autofmt_xdate()
    save(fig, "6_trends_over_time.png")
else:
    say("  (skipped trends chart: need at least 2 days with data)")

report.close()
print("\nAll results written to output/results.txt")

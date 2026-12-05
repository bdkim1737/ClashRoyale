# Clash Royale Battle Analysis
Benjamin Kim

# Clash Royale: do card levels or deck cost decide who wins?

I wanted to answer three questions with real battles from the official
Clash Royale API:

1.  Does the player with higher-level cards win more often?
2.  Do cheaper or more expensive decks win more often?
3.  Do both still matter once I account for the trophy gap between the
    players?

Each row of `battles.csv` is one 1v1 battle: when it happened, the
battle type, and for both players their starting trophies, crowns, deck,
the deck’s average elixir cost and how far their cards are below max
level. `p_won` is 1 if the first player (`p_`) won. Put `battles.csv` in
the same folder as this notebook.

## 0. How I got the data

I collected the battles myself with `collect.py`, which uses the
official API at
[developer.clashroyale.com](https://developer.clashroyale.com). API keys
only work from the IP address they were made for, so it has to run on my
own computer.

- The key goes in a file called `.env` next to the scripts, with one
  line: `CR_API_KEY=my-key`. The scripts read it from there. `.env` is
  in `.gitignore` so the key never ends up on GitHub.
- `pip install -r requirements.txt` installs everything.
- `python collect.py --battles 20000` (or
  `%run collect.py --battles 20000` in a notebook) collects the data. It
  can be stopped and restarted, and running it again on later days adds
  newer battles.

How it collects: it downloads the card list (for elixir costs), then
searches for clans in 25 random countries using common words like “king”
or “war” so it gets players at lots of skill levels, not only top
players. For every player it saves their last ~25 battles and then adds
their opponents to the queue (a “snowball” crawl) until it has enough
battles. The same battle shows up in both players’ logs, so each battle
gets an id from its time and both player tags and duplicates are
skipped. 2v2 battles and draws are skipped because there is no single
winner.

``` python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf
from scipy import stats
from IPython.display import Markdown


def show(table):
    # print a table as markdown so it looks right on GitHub (needs the tabulate package)
    display(Markdown(table.to_markdown(index=False)))


df = pd.read_csv("battles.csv")
print(df.shape)
show(df[["battle_time", "type", "game_mode", "p_trophies", "p_avg_elixir", "p_avg_level_gap",
         "o_trophies", "o_avg_elixir", "o_avg_level_gap", "p_won"]].head())
```

    (20026, 21)

| battle_time | type | game_mode | p_trophies | p_avg_elixir | p_avg_level_gap | o_trophies | o_avg_elixir | o_avg_level_gap | p_won |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| 20261205T153310.986Z | trail | Challenge_AllCards_EventDeck_NoSet | 1 | 3.75 | 5 | 1 | 3.25 | 5 | 0 |
| 20261130T211654.000Z | trail | Challenge_AllCards_EventDeck_NoSet | nan | 3.75 | 5 | nan | 4 | 5 | 1 |
| 20261129T215113.000Z | PvP | Ladder | 10024 | 3.375 | 0.625 | 10038 | 4.286 | 1.875 | 1 |
| 20261122T192019.000Z | PvP | Ladder | 10053 | 3.375 | 0.625 | 10057 | 4 | 1.875 | 0 |
| 20261122T185953.000Z | trail | Challenge_AllCards_EventDeck_NoSet | nan | 2.625 | 5 | nan | 3.125 | 5 | 0 |

## 1. Cleaning and setup

- I only keep normal ladder battles (game mode `Ladder`) and Path of
  Legends battles (`pathOfLegend`). Challenges, events, friendlies and
  clan war battles have fixed card levels or special rules, so they
  would blur the results. Ladder battles in the seasonal arenas at the
  top of the trophy road have the type `trail` instead of `PvP`, which
  is why I filter on the game mode.
- Cards of different rarities use different level numbers, so
  `avg_level_gap` is how many levels the deck’s cards are **below their
  max** on average. Lower means stronger cards. The level advantage is
  the opponent’s gap minus my gap, so a positive number means my cards
  are higher level.
- Every battle has one winning deck and one losing deck. For questions
  about one deck at a time (like elixir cost) I split each battle into
  two rows, one per deck. Then the overall win rate is exactly 50%, so
  any group above 50% really is winning more.
- For questions that compare the two players (level advantage, elixir
  difference, trophy difference) I keep one row per battle. I randomly
  pick which player counts as “player A” so the results aren’t tilted
  toward the players my crawler happened to visit.

``` python
print(df["type"].value_counts().head(8))
df = df[(df["game_mode"] == "Ladder") | (df["type"] == "pathOfLegend")]
df = df.dropna(subset=["p_avg_elixir", "o_avg_elixir", "p_avg_level_gap", "o_avg_level_gap"])
df["p_trophies"] = pd.to_numeric(df["p_trophies"], errors="coerce")
df["o_trophies"] = pd.to_numeric(df["o_trophies"], errors="coerce")
df["time"] = pd.to_datetime(df["battle_time"], format="%Y%m%dT%H%M%S.%fZ")

print("battles:", len(df))
print("different players:", pd.concat([df["p_tag"], df["o_tag"]]).nunique())
print("dates:", df["time"].min().date(), "to", df["time"].max().date())

# one row per deck
def one_side(prefix, won):
    return pd.DataFrame({
        "elixir": df[prefix + "_avg_elixir"],
        "level_gap": df[prefix + "_avg_level_gap"],
        "trophies": df[prefix + "_trophies"],
        "deck": df[prefix + "_deck"],
        "tag": df[prefix + "_tag"],
        "time": df["time"],
        "won": won,
    })

decks = pd.concat([one_side("p", df["p_won"]), one_side("o", 1 - df["p_won"])], ignore_index=True)

# one row per battle, with a random "player A"
rng = np.random.default_rng(42)
flip = rng.random(len(df)) < 0.5
sign = np.where(flip, -1, 1)

battles = pd.DataFrame({
    "elixir_diff": sign * (df["p_avg_elixir"] - df["o_avg_elixir"]),
    "level_adv": sign * (df["o_avg_level_gap"] - df["p_avg_level_gap"]),
    "trophy_diff": sign * (df["p_trophies"] - df["o_trophies"]),
    "won": np.where(flip, 1 - df["p_won"], df["p_won"]),
})

print("deck rows:", len(decks), " win rate:", decks["won"].mean())
print("battle rows:", len(battles), " player A win rate:", round(battles["won"].mean(), 3))
```

    type
    trail                     7750
    PvP                       6912
    pathOfLegend              2281
    boatBattle                1046
    riverRacePvP               855
    friendly                   718
    competitiveDuel            219
    riverRaceDuelColosseum     104
    Name: count, dtype: int64
    battles: 14621
    different players: 14856
    dates: 2026-10-01 to 2026-12-05
    deck rows: 29242  win rate: 0.5
    battle rows: 14621  player A win rate: 0.5

I use one helper for every win rate chart. It groups rows into bins,
works out the win rate and a 95% error bar for each bin, and drops bins
with fewer than 100 battles so tiny groups don’t dominate.

``` python
def win_rate_by(data, column, bins, labels):
    groups = data.groupby(pd.cut(data[column], bins, labels=labels), observed=True)["won"]
    out = groups.agg(["mean", "count"]).rename(columns={"mean": "win_rate", "count": "n"})
    out["error"] = 1.96 * np.sqrt(out["win_rate"] * (1 - out["win_rate"]) / out["n"])
    return out[out["n"] >= 100].reset_index()


def plot_win_rate(table, column, title, xlabel):
    plt.figure(figsize=(8, 4))
    plt.errorbar(table[column].astype(str), table["win_rate"], yerr=table["error"],
                 fmt="o", color="steelblue", capsize=4, markersize=8)
    plt.axhline(0.5, linestyle="--", color="grey")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("win rate")
    plt.xticks(rotation=30)
    plt.show()
```

## 2. Card levels

The x-axis is how many levels higher my cards are than my opponent’s on
average (negative means theirs are higher).

``` python
bins = [-99, -1.5, -1, -0.5, -0.125, 0.125, 0.5, 1, 1.5, 99]
labels = ["< -1.5", "-1.5 to -1", "-1 to -0.5", "-0.5 to 0", "even", "0 to 0.5", "0.5 to 1", "1 to 1.5", "> 1.5"]

levels = win_rate_by(battles, "level_adv", bins, labels)
show(levels.round(3))
plot_win_rate(levels, "level_adv", "Win rate by card level advantage", "my average card level minus opponent's")

r = stats.pointbiserialr(battles["won"], battles["level_adv"])
print("correlation r =", round(r.statistic, 3), " p =", r.pvalue)
```

| level_adv  | win_rate |    n | error |
|:-----------|---------:|-----:|------:|
| \< -1.5    |     0.27 |  215 | 0.059 |
| -1.5 to -1 |    0.382 |  539 | 0.041 |
| -1 to -0.5 |    0.401 | 1849 | 0.022 |
| -0.5 to 0  |    0.435 | 3351 | 0.017 |
| even       |    0.508 | 4206 | 0.015 |
| 0 to 0.5   |    0.595 | 2640 | 0.019 |
| 0.5 to 1   |    0.588 | 1281 | 0.027 |
| 1 to 1.5   |    0.685 |  378 | 0.047 |
| \> 1.5     |    0.778 |  162 | 0.064 |

![](readme_files/figure-commonmark/cell-5-output-2.png)

    correlation r = 0.166  p = 7.687898901087616e-91

`pointbiserialr` is just the normal Pearson correlation for when one of
the variables is 0 or 1 (lost or won).

### What card levels show

The line goes up the whole way, so card levels clearly matter. With even
cards the win rate is 50.8%, which is what it should be. Being up to
half a level ahead already jumps it to 59.5%, and being 1 to 1.5 levels
ahead gives 68.5%. Going the other way, being 1 to 1.5 levels behind
drops it to 38.2%, and more than 1.5 levels behind is only 27%. The
correlation is r = 0.166, which is small on paper, but for a single 0/1
outcome in a game with this much skill involved it is a real effect.

Big gaps are rare though. Only about 10% of battles have a gap of a full
level or more, and 38% are basically even (within 1/8 of a level). The
two ends of the chart are based on about 160 to 220 battles each, which
is why their error bars are wider. Matchmaking pairs players by
trophies, not card levels, so most of the gaps it does create are small.

## 3. Deck cost

Average elixir cost of each deck against its win rate.

``` python
bins = [0, 2.6, 3.0, 3.4, 3.8, 4.2, 4.6, 10]
labels = ["< 2.6", "2.6-3.0", "3.0-3.4", "3.4-3.8", "3.8-4.2", "4.2-4.6", "4.6+"]

cost = win_rate_by(decks, "elixir", bins, labels)
show(cost.round(3))
plot_win_rate(cost, "elixir", "Win rate by deck average elixir cost", "average elixir cost of the deck")

r = stats.pointbiserialr(decks["won"], decks["elixir"])
print("correlation r =", round(r.statistic, 3), " p =", r.pvalue)
```

| elixir  | win_rate |    n | error |
|:--------|---------:|-----:|------:|
| \< 2.6  |    0.492 |  191 | 0.071 |
| 2.6-3.0 |    0.496 | 3126 | 0.018 |
| 3.0-3.4 |    0.511 | 3583 | 0.016 |
| 3.4-3.8 |    0.526 | 7542 | 0.011 |
| 3.8-4.2 |    0.501 | 8021 | 0.011 |
| 4.2-4.6 |     0.48 | 4102 | 0.015 |
| 4.6+    |    0.446 | 2677 | 0.019 |

![](readme_files/figure-commonmark/cell-6-output-2.png)

    correlation r = -0.033  p = 1.7312598547791254e-08

And the same idea for the two players in a battle: does the deck that
costs more than the opponent’s win more?

``` python
bins = [-99, -1.5, -1, -0.5, -0.15, 0.15, 0.5, 1, 1.5, 99]
labels = ["< -1.5", "-1.5 to -1", "-1 to -0.5", "-0.5 to 0", "even", "0 to 0.5", "0.5 to 1", "1 to 1.5", "> 1.5"]

cost_diff = win_rate_by(battles, "elixir_diff", bins, labels)
plot_win_rate(cost_diff, "elixir_diff", "Win rate when my deck costs more or less than my opponent's",
              "my deck's average elixir minus opponent's")
```

![](readme_files/figure-commonmark/cell-7-output-1.png)

### What deck cost shows

Deck cost matters much less. The win rate goes up a little from cheap
decks to a peak of 52.6% for decks that cost 3.4 to 3.8 elixir (the most
common range, 7,542 decks), and then drops to 44.6% for decks that cost
4.6 or more. The comparison between the two players shows the same
thing: the deck that is more than 1.5 elixir cheaper than the opponent’s
wins 54.2%, and the one that is more than 1.5 elixir more expensive wins
43.8%.

The correlations are r = -0.033 for deck cost and r = -0.047 for the
cost difference, so the link is about four times weaker than for card
levels. The very cheap bin (under 2.6) only has 191 decks and an error
bar of about ±7 points, so I wouldn’t read anything into it. The
expensive end is based on thousands of decks, so heavy decks really do
lose more.

## 4. Putting it together

Card levels, deck cost and trophies are all mixed together (players with
more trophies tend to have higher-level cards), so I use a logistic
regression to look at all three at once. It predicts the chance of
winning from the elixir difference, the level advantage and the trophy
difference. The odds ratio says how the odds of winning change for each
+1: above 1 helps, below 1 hurts.

``` python
# Path of Legends battles don't have trophies, so the model only uses ladder battles
ladder = battles.dropna()
print("battles in the model:", len(ladder))
model = smf.logit("won ~ elixir_diff + level_adv + trophy_diff", data=ladder).fit(disp=0)

results = pd.DataFrame({
    "coefficient": model.params,
    "odds_ratio": np.exp(model.params),
    "p_value": model.pvalues,
})
show(results.reset_index().rename(columns={"index": "variable"}).round(4))
print("pseudo R-squared:", round(model.prsquared, 4))

# per 10 trophies is easier to read than per 1 trophy (matchmaking keeps most gaps small)
print("odds ratio per 10 trophies:", round(np.exp(10 * model.params["trophy_diff"]), 3))
print("median trophy gap:", ladder["trophy_diff"].abs().median())
```

    battles in the model: 12514

| variable    | coefficient | odds_ratio | p_value |
|:------------|------------:|-----------:|--------:|
| Intercept   |       0.017 |     1.0172 |  0.3493 |
| elixir_diff |      -0.126 |     0.8816 |       0 |
| level_adv   |      0.5995 |     1.8212 |       0 |
| trophy_diff |     -0.0036 |     0.9964 |   0.004 |

    pseudo R-squared: 0.0245
    odds ratio per 10 trophies: 0.965
    median trophy gap: 2.0

### What the model shows

The model uses the 12,514 ladder battles (Path of Legends battles have
no trophies). Card levels are by far the biggest effect: each extra
level of advantage multiplies the odds of winning by about 1.8. Each
extra elixir of deck cost multiplies them by 0.88, so about 12% lower
odds. Both have p-values of basically 0, and the numbers barely change
from the separate charts. I also ran it without trophies on all 14,621
battles and got 1.84 and 0.88, so trophies aren’t what’s behind the
level effect. The level advantage and the trophy difference are almost
uncorrelated (r = 0.005) in single battles.

The trophy difference is tiny in practice because matchmaking keeps the
median gap at 2 trophies. Its effect is small and goes the “wrong” way:
10 more trophies than the opponent gives 3.5% lower odds (p = 0.004). I
don’t have a good explanation for that from this data, so I’d treat it
as a question and not a result.

The pseudo R-squared is only 0.025, which means levels, cost and
trophies explain a small part of who wins. Most of a battle comes down
to how people play, and that isn’t in the data.

## 5. Best and worst cards

A player keeps the same deck for many battles, and the players my
crawler visited show up in up to 25 of their own battles. So a plain win
rate per card can be driven by a handful of players. Goblin Hut is a
good example: 300 of its 658 decks come from just 3 players, and its
plain win rate is 32%. To avoid that, I first work out each player’s win
rate with the card and then average those, so every player counts once.
I only keep cards played by at least 150 different players. The chart
shows the 10 best and 10 worst.

``` python
cards = decks.assign(card=decks["deck"].str.split("|")).explode("card")
# each player's win rate with each card, then the average over players
per_player = cards.groupby(["card", "tag"])["won"].mean()
card_stats = per_player.groupby("card").agg(["mean", "count"]).rename(columns={"mean": "win_rate", "count": "players"})
card_stats = card_stats[card_stats["players"] >= 150].sort_values("win_rate", ascending=False)

# the plain win rate (every deck counts once) for comparison
card_stats["plain_win_rate"] = cards.groupby("card")["won"].mean()

both = pd.concat([card_stats.head(10), card_stats.tail(10)]).reset_index()

plt.figure(figsize=(8, 7))
sns.barplot(data=both, x="win_rate", y="card", color="steelblue")
plt.axvline(0.5, linestyle="--", color="grey")
plt.xlim(0.3, 0.7)
plt.title("Cards with the best and worst win rates (each player counts once, 150+ players)")
plt.xlabel("average win rate of the players using it")
plt.show()

print("Best 10 cards")
show(card_stats.head(10).reset_index().round(3))
print("Worst 10 cards")
show(card_stats.tail(10).iloc[::-1].reset_index().round(3))
print(len(card_stats), "cards are played by 150+ players")
```

![](readme_files/figure-commonmark/cell-9-output-1.png)

    Best 10 cards

| card           | win_rate | players | plain_win_rate |
|:---------------|---------:|--------:|---------------:|
| Mini P.E.K.K.A |    0.548 |    3001 |          0.543 |
| Valkyrie       |    0.546 |    4326 |          0.534 |
| Mega Knight    |    0.542 |    3553 |          0.546 |
| Firecracker    |    0.542 |    3485 |          0.543 |
| Goblin Gang    |    0.537 |    1889 |          0.548 |
| Hog Rider      |    0.537 |    3162 |          0.535 |
| The Log        |    0.537 |    3936 |          0.554 |
| Arrows         |    0.536 |    3896 |          0.534 |
| Electro Wizard |    0.535 |    1815 |          0.543 |
| Bats           |    0.534 |    1898 |          0.527 |

    Worst 10 cards

| card              | win_rate | players | plain_win_rate |
|:------------------|---------:|--------:|---------------:|
| Archer Queen      |    0.367 |     358 |           0.35 |
| Elixir Collector  |    0.368 |     269 |          0.368 |
| Fisherman         |    0.375 |     187 |          0.319 |
| Goblin Demolisher |    0.388 |     156 |          0.441 |
| Goblin Giant      |    0.389 |     264 |          0.414 |
| Lava Hound        |    0.395 |     211 |          0.358 |
| Void              |    0.397 |     186 |          0.377 |
| Three Musketeers  |    0.397 |     251 |           0.37 |
| Goblin Curse      |    0.408 |     305 |          0.382 |
| Goblinstein       |    0.408 |     158 |           0.39 |

    117 cards are played by 150+ players

### What the cards show

The best cards are mostly cheap, flexible cards: Mini P.E.K.K.A (54.8%),
Valkyrie (54.6%), Firecracker, The Log, Arrows and Bats, plus Mega
Knight (54.2%). They are also some of the most played cards, with 1,800
to 4,300 players each, so these numbers are pretty solid.

The worst cards are mostly expensive or slow cards: Elixir Collector
(36.8%), Three Musketeers, Lava Hound, Goblin Giant and the Archer Queen
champion (36.7%). That fits with expensive decks losing more in the last
section. It isn’t just card levels either: Lava Hound and Elixir
Collector decks are actually a bit better leveled than average. Archer
Queen decks are the exception, at about a third of a level below
average.

Counting each player once makes a difference. Goblin Hut had the worst
plain win rate (32%), but that came from three players, and it isn’t in
the bottom 10 anymore. Fisherman moves the other way (32% plain, 37.5%
per player). These cards have fewer players (150 to 360), so the bottom
of the list is less certain than the top.

## 6. Do better players use cheaper decks?

Average deck cost in each 1,000-trophy range.

``` python
by_trophies = decks.dropna(subset=["trophies"]).copy()
by_trophies["trophy_range"] = (by_trophies["trophies"] // 1000 * 1000).astype(int)

summary = by_trophies.groupby("trophy_range").agg(avg_elixir=("elixir", "mean"), decks=("elixir", "count"))
summary = summary[summary["decks"] >= 100].reset_index()
show(summary.round(3))

plt.plot(summary["trophy_range"], summary["avg_elixir"], marker="o", color="steelblue")
plt.xlabel("starting trophies (range start)")
plt.ylabel("average elixir cost")
plt.title("Average deck cost by trophy range")
plt.show()

r = stats.pearsonr(by_trophies["trophies"], by_trophies["elixir"])
print("correlation r =", round(r.statistic, 3), " p =", r.pvalue)
```

| trophy_range | avg_elixir | decks |
|-------------:|-----------:|------:|
|         1000 |      3.838 |   332 |
|         2000 |      3.702 |   141 |
|         5000 |      3.953 |   126 |
|         6000 |       3.66 |   145 |
|         7000 |      3.754 |  3115 |
|         8000 |       3.81 |  1879 |
|         9000 |      3.813 |  1634 |
|        10000 |       3.84 |  2149 |
|        11000 |      3.667 |   957 |
|        12000 |      3.729 |  2293 |
|        13000 |      3.871 |  1299 |
|        14000 |      3.906 | 10797 |

![](readme_files/figure-commonmark/cell-10-output-2.png)

    correlation r = 0.072  p = 5.967355564223689e-30

### What trophy range shows

No. There isn’t a clear trend: the average stays between about 3.66 and
3.95 in every range, and the correlation is only r = 0.072. The highest
range, 14,000+ trophies (the seasonal arenas at the top of the trophy
road), actually has some of the most expensive decks at 3.91. My data is
also lopsided: 10,797 of the decks are from 14,000+ and only a few
hundred are from 2,000 to 7,000 trophies, because the crawler mostly
found active players near the top.

## 7. Over time

A battle log only holds a player’s last ~25 battles. Players who play a
lot only reach back a few days, but players who rarely play reach back
weeks, so most battles are from the last week before I collected and the
older days only have a few. To smooth that out I group by week and drop
weeks with fewer than 100 decks.

``` python
decks["week"] = decks["time"].dt.to_period("W").dt.start_time.dt.date
weekly = decks.groupby("week").agg(avg_elixir=("elixir", "mean"), decks=("elixir", "count"))
weekly = weekly[weekly["decks"] >= 100].reset_index()
weekly["error"] = 1.96 * decks.groupby("week")["elixir"].std().loc[weekly["week"]].values / np.sqrt(weekly["decks"])
show(weekly.round(3))

plt.figure(figsize=(8, 4))
plt.errorbar(weekly["week"].astype(str), weekly["avg_elixir"], yerr=weekly["error"],
             fmt="o-", color="steelblue", capsize=4)
plt.ylabel("average elixir cost")
plt.xlabel("week starting")
plt.title("Average deck cost per week (95% error bars)")
plt.xticks(rotation=30)
plt.show()
```

| week       | avg_elixir | decks | error |
|:-----------|-----------:|------:|------:|
| 2026-09-28 |      3.688 |   176 | 0.072 |
| 2026-10-05 |      3.673 |   414 | 0.052 |
| 2026-10-12 |      3.671 |   378 | 0.047 |
| 2026-10-19 |      3.765 |   514 | 0.056 |
| 2026-10-26 |      3.764 |   690 | 0.046 |
| 2026-11-02 |      3.777 |  1028 | 0.036 |
| 2026-11-09 |      3.717 |   772 | 0.039 |
| 2026-11-16 |      3.836 |  1400 | 0.031 |
| 2026-11-23 |      3.761 |  3312 |  0.02 |
| 2026-11-30 |      3.837 | 20558 | 0.008 |

![](readme_files/figure-commonmark/cell-11-output-2.png)

### What the timeline shows

The average deck cost goes up from about 3.67 in early October to 3.84
in the last week of November. The error bars for the October weeks and
the last week don’t overlap, so the change is probably not chance.

I’m careful with this one though. The older weeks only come from players
who rarely play, because active players’ battle logs don’t go back that
far. So the change could be a change in who is in the data, not a change
in what decks people use. Running `collect.py` every week would give a
fairer timeline.

## Conclusions

**What I found**

- **Card levels matter the most.** Being 1 to 1.5 levels ahead wins
  68.5% of the time and being 1 to 1.5 levels behind wins only 38.2%.
  Each level of advantage makes the odds of winning about 1.8 times
  higher, and that holds up with deck cost and trophies in the model.
- **Cheaper decks win a little more, and very expensive decks lose
  more.** Decks at 3.4 to 3.8 elixir do best (52.6%) and decks at 4.6+
  do worst (44.6%), but the effect is about four times weaker than card
  levels.
- **Trophies don’t explain either one.** Matchmaking keeps the trophy
  gap at a couple of trophies, and the level and cost effects are the
  same with and without trophies in the model.
- The best cards are cheap, flexible ones (Mini P.E.K.K.A, Valkyrie,
  Firecracker) and the worst are expensive ones (Elixir Collector, Three
  Musketeers, Lava Hound).

**Limits**

- Correlation isn’t causation. Players with higher card levels have
  usually played longer, so they may also just be better. The trophy
  difference in the model only partly fixes this.
- Matchmaking pairs players with similar trophies, so big level gaps are
  rare and the extreme bins have fewer battles.
- The snowball crawl isn’t a random sample of players. It follows
  opponents, so it can drift toward players at similar levels.
- Battle logs only go back ~25 battles per player, so most of the data
  is from the last week or two. A balance update could change the
  results.
- Battles aren’t fully independent. The players my crawler visited show
  up in up to 25 battles each with the same deck, so the p-values are
  probably smaller than they should be. That’s why I count each player
  once for the card section.
- Most battles are from players at 7,000+ trophies, so the results may
  not apply to newer players.

**Next step I’d try**: compare whole deck archetypes (for example decks
with a Golem vs decks with Hog Rider) instead of single cards.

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

df = pd.read_csv("battles.csv")
print(df.shape)
df.head()
```

    (20026, 21)

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | battle_id | battle_time | type | game_mode | arena | p_tag | p_trophies | p_crowns | p_deck | p_avg_elixir | ... | p_clan | p_country | o_tag | o_trophies | o_crowns | o_deck | o_avg_elixir | o_avg_level_gap | o_clan | p_won |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| 0 | 20261205T153310.986Z\_#8YLPQ2GQ9\_#U9JRJQVJP | 20261205T153310.986Z | trail | Challenge_AllCards_EventDeck_NoSet | Legendary Arena | \#8YLPQ2GQ9 | 1.0 | 1 | Arrows\|Dart Goblin\|Goblin Gang\|Miner\|Minion Ho... | 3.750 | ... | \#G2Y9YPCY | Latvia | \#U9JRJQVJP | 1.0 | 2 | Goblin Barrel\|Goblin Gang\|Ice Spirit\|Inferno T... | 3.250 | 5.000 | \#GQU0QQGR | 0 |
| 1 | 20261130T211654.000Z\_#2022PRQ2RV\_#8YLPQ2GQ9 | 20261130T211654.000Z | trail | Challenge_AllCards_EventDeck_NoSet | Legendary Arena | \#8YLPQ2GQ9 | NaN | 1 | Arrows\|Dart Goblin\|Goblin Gang\|Miner\|Minion Ho... | 3.750 | ... | \#G2Y9YPCY | Latvia | \#2022PRQ2RV | NaN | 0 | Bowler\|Freeze\|Graveyard\|Ice Wizard\|Inferno Dra... | 4.000 | 5.000 | \#QVQQCUC9 | 1 |
| 2 | 20261129T215113.000Z\_#8YLPQ2GQ9\_#VYYCYL8RP | 20261129T215113.000Z | PvP | Ladder | Lumberlove Cabin | \#8YLPQ2GQ9 | 10024.0 | 2 | Baby Dragon\|Bomber\|Electro Wizard\|Graveyard\|Ho... | 3.375 | ... | \#G2Y9YPCY | Latvia | \#VYYCYL8RP | 10038.0 | 1 | Baby Dragon\|Executioner\|Mini P.E.K.K.A\|Mirror\|... | 4.286 | 1.875 | \#GCPU2VGR | 1 |
| 3 | 20261122T192019.000Z\_#20CJ80UQGR\_#8YLPQ2GQ9 | 20261122T192019.000Z | PvP | Ladder | Lumberlove Cabin | \#8YLPQ2GQ9 | 10053.0 | 1 | Baby Dragon\|Bomber\|Electro Wizard\|Graveyard\|Ho... | 3.375 | ... | \#G2Y9YPCY | Latvia | \#20CJ80UQGR | 10057.0 | 2 | Arrows\|Balloon\|Goblin Barrel\|Magic Archer\|Skel... | 4.000 | 1.875 | \#GRQ8VP92 | 0 |
| 4 | 20261122T185953.000Z\_#2J9GLPCUR\_#8YLPQ2GQ9 | 20261122T185953.000Z | trail | Challenge_AllCards_EventDeck_NoSet | Legendary Arena | \#8YLPQ2GQ9 | NaN | 1 | Cannon\|Fireball\|Hog Rider\|Ice Golem\|Ice Spirit... | 2.625 | ... | \#G2Y9YPCY | Latvia | \#2J9GLPCUR | NaN | 3 | Bats\|Giant\|Goblins\|Hog Rider\|Miner\|Wall Breake... | 3.125 | 5.000 | \#QJRRVG8Y | 0 |

<p>5 rows × 21 columns</p>
</div>

## 1. Cleaning and setup

- I only keep normal ladder (`PvP`) and Path of Legends battles.
  Challenges and events have fixed card levels or special rules, so they
  would blur the results.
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
df = df[df["type"].isin(["PvP", "pathOfLegend"])]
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

    battles: 9193
    different players: 9469
    dates: 2026-10-01 to 2026-12-05
    deck rows: 18386  win rate: 0.5
    battle rows: 9193  player A win rate: 0.489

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
display(levels.round(3))
plot_win_rate(levels, "level_adv", "Win rate by card level advantage", "my average card level minus opponent's")

r = stats.pointbiserialr(battles["won"], battles["level_adv"])
print("correlation r =", round(r.statistic, 3), " p =", r.pvalue)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | level_adv  | win_rate | n    | error |
|-----|------------|----------|------|-------|
| 0   | \< -1.5    | 0.235    | 221  | 0.056 |
| 1   | -1.5 to -1 | 0.351    | 519  | 0.041 |
| 2   | -1 to -0.5 | 0.415    | 1225 | 0.028 |
| 3   | -0.5 to 0  | 0.468    | 1796 | 0.023 |
| 4   | even       | 0.494    | 2340 | 0.020 |
| 5   | 0 to 0.5   | 0.542    | 1544 | 0.025 |
| 6   | 0.5 to 1   | 0.562    | 1038 | 0.030 |
| 7   | 1 to 1.5   | 0.634    | 361  | 0.050 |
| 8   | \> 1.5     | 0.745    | 149  | 0.070 |

</div>

![](readme_files/figure-commonmark/cell-5-output-2.png)

    correlation r = 0.161  p = 2.504743845772594e-54

`pointbiserialr` is just the normal Pearson correlation for when one of
the variables is 0 or 1 (lost or won).

### What card levels show

> *To write after running:* how steep is the line? What is the win rate
> when your cards are about 1 level higher (and 1 level lower)? Quote r.
> Check the `n` column: how common are big level gaps?

## 3. Deck cost

Average elixir cost of each deck against its win rate.

``` python
bins = [0, 2.6, 3.0, 3.4, 3.8, 4.2, 4.6, 10]
labels = ["< 2.6", "2.6-3.0", "3.0-3.4", "3.4-3.8", "3.8-4.2", "4.2-4.6", "4.6+"]

cost = win_rate_by(decks, "elixir", bins, labels)
display(cost.round(3))
plot_win_rate(cost, "elixir", "Win rate by deck average elixir cost", "average elixir cost of the deck")

r = stats.pointbiserialr(decks["won"], decks["elixir"])
print("correlation r =", round(r.statistic, 3), " p =", r.pvalue)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | elixir  | win_rate | n    | error |
|-----|---------|----------|------|-------|
| 0   | \< 2.6  | 0.482    | 110  | 0.093 |
| 1   | 2.6-3.0 | 0.485    | 2273 | 0.021 |
| 2   | 3.0-3.4 | 0.504    | 2344 | 0.020 |
| 3   | 3.4-3.8 | 0.522    | 5117 | 0.014 |
| 4   | 3.8-4.2 | 0.508    | 4829 | 0.014 |
| 5   | 4.2-4.6 | 0.480    | 2205 | 0.021 |
| 6   | 4.6+    | 0.450    | 1508 | 0.025 |

</div>

![](readme_files/figure-commonmark/cell-6-output-2.png)

    correlation r = -0.018  p = 0.013660102601028765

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

> *To write after running:* do cheap or expensive decks win more, and by
> how much compared with card levels? Are the extreme bins (very cheap /
> very expensive) based on enough battles to trust?

## 4. Putting it together

Card levels, deck cost and trophies are all mixed together (players with
more trophies tend to have higher-level cards), so I use a logistic
regression to look at all three at once. It predicts the chance of
winning from the elixir difference, the level advantage and the trophy
difference. The odds ratio says how the odds of winning change for each
+1: above 1 helps, below 1 hurts.

``` python
model = smf.logit("won ~ elixir_diff + level_adv + trophy_diff", data=battles.dropna()).fit(disp=0)

results = pd.DataFrame({
    "coefficient": model.params,
    "odds_ratio": np.exp(model.params),
    "p_value": model.pvalues,
})
display(results.round(4))
print("pseudo R-squared:", round(model.prsquared, 4))

# odds ratio for 100 trophies is easier to read than for 1 trophy
print("odds ratio per 100 trophies:", round(np.exp(100 * model.params["trophy_diff"]), 3))
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|             | coefficient | odds_ratio | p_value |
|-------------|-------------|------------|---------|
| Intercept   | -0.0471     | 0.9540     | 0.0510  |
| elixir_diff | -0.0596     | 0.9421     | 0.0385  |
| level_adv   | 0.4774      | 1.6119     | 0.0000  |
| trophy_diff | -0.0007     | 0.9993     | 0.5956  |

</div>

    pseudo R-squared: 0.0223
    odds ratio per 100 trophies: 0.934

### What the model shows

> *To write after running:* which of the three has the biggest effect?
> Does level advantage still matter with trophies in the model? The
> pseudo R-squared will be small because most of a battle comes down to
> how people play, which isn’t in the data.

## 5. Best and worst cards

Win rate for every card that shows up in at least 300 decks. The chart
shows the 10 best and 10 worst.

``` python
cards = decks.assign(card=decks["deck"].str.split("|")).explode("card")
card_stats = cards.groupby("card")["won"].agg(["mean", "count"]).rename(columns={"mean": "win_rate", "count": "decks"})
card_stats = card_stats[card_stats["decks"] >= 300].sort_values("win_rate", ascending=False)

both = pd.concat([card_stats.head(10), card_stats.tail(10)]).reset_index()

plt.figure(figsize=(8, 7))
sns.barplot(data=both, x="win_rate", y="card", color="steelblue")
plt.axvline(0.5, linestyle="--", color="grey")
plt.xlim(0.4, 0.6)
plt.title("Cards with the best and worst win rates (300+ decks)")
plt.xlabel("win rate")
plt.show()

display(card_stats.head(10).round(3))
```

![](readme_files/figure-commonmark/cell-9-output-1.png)

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|                 | win_rate | decks |
|-----------------|----------|-------|
| card            |          |       |
| Goblin Gang     | 0.542    | 2757  |
| Tesla           | 0.538    | 2708  |
| The Log         | 0.538    | 5721  |
| Mega Knight     | 0.534    | 4495  |
| Skeleton Barrel | 0.533    | 1557  |
| Furnace         | 0.532    | 775   |
| Firecracker     | 0.528    | 3802  |
| Knight          | 0.527    | 3929  |
| Hog Rider       | 0.527    | 4022  |
| Goblin Barrel   | 0.525    | 4075  |

</div>

### What the cards show

> *To write after running:* which cards top the list? With 100+ cards
> some will look good or bad by chance, so focus on cards with lots of
> decks and a gap of a few points from 50%.

## 6. Do better players use cheaper decks?

Average deck cost in each 1,000-trophy range.

``` python
by_trophies = decks.dropna(subset=["trophies"]).copy()
by_trophies["trophy_range"] = (by_trophies["trophies"] // 1000) * 1000

summary = by_trophies.groupby("trophy_range").agg(avg_elixir=("elixir", "mean"), decks=("elixir", "count"))
summary = summary[summary["decks"] >= 100].reset_index()
display(summary.round(3))

plt.plot(summary["trophy_range"], summary["avg_elixir"], marker="o", color="steelblue")
plt.xlabel("starting trophies (range start)")
plt.ylabel("average elixir cost")
plt.title("Average deck cost by trophy range")
plt.show()

r = stats.pearsonr(by_trophies["trophies"], by_trophies["elixir"])
print("correlation r =", round(r.statistic, 3), " p =", r.pvalue)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | trophy_range | avg_elixir | decks |
|-----|--------------|------------|-------|
| 0   | 1000.0       | 3.838      | 332   |
| 1   | 2000.0       | 3.702      | 141   |
| 2   | 5000.0       | 3.953      | 126   |
| 3   | 6000.0       | 3.660      | 145   |
| 4   | 7000.0       | 3.754      | 3115  |
| 5   | 8000.0       | 3.810      | 1879  |
| 6   | 9000.0       | 3.813      | 1634  |
| 7   | 10000.0      | 3.840      | 2149  |
| 8   | 11000.0      | 3.667      | 957   |
| 9   | 12000.0      | 3.729      | 2293  |
| 10  | 13000.0      | 3.871      | 1299  |

</div>

![](readme_files/figure-commonmark/cell-10-output-2.png)

    correlation r = -0.002  p = 0.7908951384342775

### What trophy range shows

> *To write after running:* does average cost go up or down as trophies
> rise?

## 7. Over time

A battle log only holds a player’s last ~25 battles, so one run of
`collect.py` covers a few days. Running it again on later days builds up
a longer timeline.

``` python
decks["day"] = decks["time"].dt.date
daily = decks.groupby("day").agg(avg_elixir=("elixir", "mean"), decks=("elixir", "count"))
daily = daily[daily["decks"] >= 100].reset_index()
display(daily.round(3))

fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
top.plot(daily["day"], daily["avg_elixir"], marker="o", color="steelblue")
top.set_ylabel("average elixir cost")
top.set_title("Average deck cost per day")
bottom.bar(daily["day"], daily["decks"], color="steelblue")
bottom.set_ylabel("decks collected")
plt.xticks(rotation=30)
plt.show()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | day        | avg_elixir | decks |
|-----|------------|------------|-------|
| 0   | 2026-10-11 | 3.786      | 110   |
| 1   | 2026-10-23 | 3.770      | 104   |
| 2   | 2026-10-24 | 3.606      | 110   |
| 3   | 2026-10-26 | 3.761      | 106   |
| 4   | 2026-10-27 | 3.704      | 226   |
| 5   | 2026-10-29 | 3.935      | 102   |
| 6   | 2026-11-02 | 3.895      | 172   |
| 7   | 2026-11-03 | 3.845      | 130   |
| 8   | 2026-11-04 | 3.678      | 126   |
| 9   | 2026-11-05 | 3.678      | 192   |
| 10  | 2026-11-06 | 3.822      | 116   |
| 11  | 2026-11-07 | 3.813      | 100   |
| 12  | 2026-11-08 | 3.767      | 138   |
| 13  | 2026-11-09 | 3.612      | 146   |
| 14  | 2026-11-11 | 3.653      | 110   |
| 15  | 2026-11-12 | 3.789      | 100   |
| 16  | 2026-11-15 | 3.781      | 112   |
| 17  | 2026-11-17 | 3.795      | 180   |
| 18  | 2026-11-18 | 3.887      | 208   |
| 19  | 2026-11-19 | 3.856      | 180   |
| 20  | 2026-11-20 | 3.803      | 222   |
| 21  | 2026-11-21 | 3.780      | 164   |
| 22  | 2026-11-22 | 3.910      | 240   |
| 23  | 2026-11-23 | 3.588      | 296   |
| 24  | 2026-11-24 | 3.833      | 284   |
| 25  | 2026-11-25 | 3.825      | 232   |
| 26  | 2026-11-26 | 3.725      | 342   |
| 27  | 2026-11-27 | 3.677      | 404   |
| 28  | 2026-11-28 | 3.842      | 536   |
| 29  | 2026-11-29 | 3.825      | 558   |
| 30  | 2026-11-30 | 3.784      | 790   |
| 31  | 2026-12-01 | 3.792      | 790   |
| 32  | 2026-12-02 | 3.755      | 1136  |
| 33  | 2026-12-03 | 3.764      | 2050  |
| 34  | 2026-12-04 | 3.750      | 2856  |
| 35  | 2026-12-05 | 3.750      | 3062  |

</div>

![](readme_files/figure-commonmark/cell-11-output-2.png)

### What the timeline shows

> *To write after running:* is deck cost steady, or does it move (for
> example after a balance update)?

## Conclusions

**What I found**

> *To write after running:* one bullet per question from the top: card
> levels, deck cost, and whether both hold up with trophies in the
> model.

**Limits**

- Correlation isn’t causation. Players with higher card levels have
  usually played longer, so they may also just be better. The trophy
  difference in the model only partly fixes this.
- Matchmaking pairs players with similar trophies, so big level gaps are
  rare and the extreme bins have fewer battles.
- The snowball crawl isn’t a random sample of players. It follows
  opponents, so it can drift toward players at similar levels.
- Battle logs only go back ~25 battles per player, so the data covers
  days, not months. A balance update could change the results.

**Next step I’d try**: compare whole deck archetypes (for example decks
with a Golem vs decks with Hog Rider) instead of single cards.

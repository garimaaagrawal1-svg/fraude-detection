"""Exploratory data analysis for the Sparkov training split: summary tables and figures.

Each ``*_table`` function returns the numbers behind one figure; each ``plot_*`` function draws
that figure from its table. :func:`run_all` writes every table to ``results/tables/eda_*.csv``
and every figure to ``results/figures/eda/*.png``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MultipleLocator, PercentFormatter

from src.data.load import CARD_ID, TARGET, TIME_COLUMN

logger = logging.getLogger(__name__)

DPI = 150

# Reference palette (light mode): categorical slots 1-2 and text/surface tokens.
GENUINE_COLOR = "#2a78d6"
FRAUD_COLOR = "#eb6834"
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
CLASS_COLORS = {0: GENUINE_COLOR, 1: FRAUD_COLOR}
CLASS_NAMES = {0: "Genuine", 1: "Fraud"}

AMOUNT_BINS = np.logspace(0, np.log10(30_000), 61)
DISTANCE_BINS = np.linspace(0, 160, 65)


def apply_style() -> None:
    """Set shared matplotlib defaults: readable sizes, recessive axes, consistent colours."""
    plt.rcParams.update({
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 11,
        "axes.labelcolor": TEXT_SECONDARY,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "text.color": TEXT_PRIMARY,
        "legend.frameon": False,
        "lines.linewidth": 2,
    })


def _thousands(x, _pos=None) -> str:
    return f"{x:,.0f}"


def _kilo(x, _pos=None) -> str:
    return f"{x / 1000:,.0f}K" if x else "0"


# ---------------------------------------------------------------------------- tables

def class_counts_table(df: pd.DataFrame) -> pd.DataFrame:
    """Transaction count and share per class."""
    counts = df[TARGET].value_counts().sort_index()
    return pd.DataFrame({
        "class": [CLASS_NAMES[int(k)] for k in counts.index],
        "is_fraud": counts.index.astype(int),
        "count": counts.to_numpy(),
        "share": (counts / counts.sum()).to_numpy(),
    })


def _summary_by_class(df: pd.DataFrame, col: str) -> pd.DataFrame:
    q = df.groupby(TARGET, observed=True)[col].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    q.index = [CLASS_NAMES[int(i)] for i in q.index]
    return q.rename_axis("class").reset_index()


def amount_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Amount quantiles per class."""
    return _summary_by_class(df, "amt")


def amount_band_table(df: pd.DataFrame) -> pd.DataFrame:
    """Fraud rate and share of all fraud by amount band."""
    bands = pd.cut(df["amt"], [0, 10, 50, 100, 200, 300, 500, 1000, 1500, np.inf], right=False)
    g = df.groupby(bands, observed=True)[TARGET].agg(transactions="size", fraud="sum")
    g["fraud_rate"] = g["fraud"] / g["transactions"]
    g["share_of_fraud"] = g["fraud"] / g["fraud"].sum()
    return g.rename_axis("amount_band").reset_index().astype({"amount_band": str})


def _rate_by(df: pd.DataFrame, key: str | pd.Series, name: str) -> pd.DataFrame:
    g = df.groupby(key, observed=True)[TARGET].agg(transactions="size", fraud="sum")
    g["fraud_rate"] = g["fraud"] / g["transactions"]
    return g.rename_axis(name).reset_index()


def hourly_rate_table(df: pd.DataFrame) -> pd.DataFrame:
    """Transactions, fraud count and fraud rate per hour of day."""
    return _rate_by(df, "hour", "hour")


def category_rate_table(df: pd.DataFrame) -> pd.DataFrame:
    """Transactions, fraud count and fraud rate per merchant category, highest rate first."""
    out = _rate_by(df, df["category"].astype(str), "category")
    return out.sort_values("fraud_rate", ascending=False).reset_index(drop=True)


def weekly_fraud_table(df: pd.DataFrame) -> pd.DataFrame:
    """Transactions and fraud per calendar week (weeks start Monday).

    ``full_week`` is False for the partial first and last weeks of the split.
    """
    week = df[TIME_COLUMN].dt.to_period("W-SUN").dt.start_time.rename("week_start")
    out = _rate_by(df, week, "week_start")
    days = df.groupby(week)[TIME_COLUMN].agg(lambda t: t.dt.normalize().nunique())
    out["full_week"] = (days.to_numpy() == 7)
    return out


def distance_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Customer-to-merchant distance (km) quantiles per class."""
    return _summary_by_class(df, "distance_km")


def card_activity_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per card: transaction count, fraud count, first fraud position, has_fraud."""
    g = df.groupby(CARD_ID, observed=True)[TARGET].agg(transactions="size", fraud="sum")
    g["has_fraud"] = g["fraud"] > 0
    return g.reset_index()


def card_activity_summary(cards: pd.DataFrame) -> pd.DataFrame:
    """Quantiles of transactions per card, for all cards and split by whether a card had fraud."""
    only_fraud = cards["fraud"] == cards["transactions"]
    groups = {"all cards": cards, "cards with fraud": cards[cards["has_fraud"]],
              "cards without fraud": cards[~cards["has_fraud"]],
              "cards with only fraud": cards[only_fraud],
              "cards with fraud and genuine": cards[cards["has_fraud"] & ~only_fraud]}
    rows = []
    for name, part in groups.items():
        d = part["transactions"].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])
        rows.append({"group": name, **d.to_dict(), "total_transactions": int(part["transactions"].sum()),
                     "total_fraud": int(part["fraud"].sum())})
    return pd.DataFrame(rows)


HISTORY_BINS = (0, 5, 10, 20, 50, 100, np.inf)


def history_position_table(df: pd.DataFrame) -> pd.DataFrame:
    """Fraud rate by a transaction's position in its card's history (0 = card's first seen row).

    Uses only earlier rows of the same card in this split (cumulative count in time order).
    """
    pos = df.sort_values(TIME_COLUMN, kind="stable").groupby(CARD_ID, observed=True).cumcount()
    band = pd.cut(pos.reindex(df.index), HISTORY_BINS, right=False)
    out = _rate_by(df, band, "prior_card_transactions")
    out["share_of_fraud"] = out["fraud"] / out["fraud"].sum()
    return out.astype({"prior_card_transactions": str})


def fraud_burst_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per fraud card: number of fraud rows and the hours between its first and last fraud."""
    fraud = df[df[TARGET] == 1]
    g = fraud.groupby(CARD_ID, observed=True)[TIME_COLUMN].agg(fraud="size", first="min", last="max")
    g["span_hours"] = (g["last"] - g["first"]).dt.total_seconds() / 3600
    return g.reset_index()


# ---------------------------------------------------------------------------- figures

def plot_class_counts(table: pd.DataFrame) -> plt.Figure:
    """Figure 1: class imbalance with exact counts."""
    fig, ax = plt.subplots(figsize=(7, 3))
    colors = [CLASS_COLORS[int(k)] for k in table["is_fraud"]]
    bars = ax.barh(table["class"], table["count"], color=colors, height=0.55)
    for bar, count, share in zip(bars, table["count"], table["share"]):
        ax.text(bar.get_width() + table["count"].max() * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{count:,}  ({share:.2%})", va="center", color=TEXT_PRIMARY)
    ax.set_xlim(0, table["count"].max() * 1.3)
    ax.xaxis.set_major_formatter(FuncFormatter(_kilo))
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Transactions")
    ax.set_title("Class balance, Sparkov train split")
    fig.tight_layout()
    return fig


def _class_density(ax, df: pd.DataFrame, col: str, bins: np.ndarray, fill: bool = True) -> None:
    for cls in (0, 1):
        values = df.loc[df[TARGET] == cls, col]
        weights = np.full(len(values), 1 / len(values))
        if fill:
            ax.hist(values, bins=bins, weights=weights, histtype="stepfilled", alpha=0.25,
                    color=CLASS_COLORS[cls], edgecolor="none")
        ax.hist(values, bins=bins, weights=weights, histtype="step", linewidth=2,
                color=CLASS_COLORS[cls], label=f"{CLASS_NAMES[cls]} (n={len(values):,})")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Share of class's transactions")
    ax.legend(loc="upper right")


def plot_amount_distribution(df: pd.DataFrame) -> plt.Figure:
    """Figure 2: amount distribution per class, log-scaled x axis, each class normalised to 100%."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    _class_density(ax, df, "amt", AMOUNT_BINS)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _p: f"${x:,.0f}"))
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Transaction amount (log scale)")
    ax.set_title("Amount distribution, fraud vs genuine")
    fig.tight_layout()
    return fig


def plot_hourly_rate(table: pd.DataFrame, overall_rate: float) -> plt.Figure:
    """Figure 3: fraud rate by hour of day, with the overall rate as a reference line."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(table["hour"], table["fraud_rate"], color=GENUINE_COLOR, width=0.8)
    ax.axhline(overall_rate, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
    ax.text(12.5, overall_rate * 1.08, f"overall {overall_rate:.2%}", ha="center", va="bottom",
            color=TEXT_SECONDARY, fontsize=10)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlim(-0.7, 23.7)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Fraud rate")
    ax.set_title("Fraud rate by hour of day")
    fig.tight_layout()
    return fig


def plot_category_rate(table: pd.DataFrame, overall_rate: float) -> plt.Figure:
    """Figure 4: fraud rate per category, sorted horizontal bars with value labels."""
    t = table.sort_values("fraud_rate")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(t["category"], t["fraud_rate"], color=GENUINE_COLOR, height=0.7)
    for y, rate in enumerate(t["fraud_rate"]):
        ax.text(rate + t["fraud_rate"].max() * 0.01, y, f"{rate:.2%}", va="center", fontsize=9,
                color=TEXT_SECONDARY)
    ax.axvline(overall_rate, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
    ax.text(overall_rate, len(t) - 0.4, f" overall {overall_rate:.2%}", color=TEXT_SECONDARY,
            fontsize=9, va="bottom")
    ax.set_xlim(0, t["fraud_rate"].max() * 1.15)
    ax.set_ylim(-0.6, len(t) + 0.2)
    ax.xaxis.set_major_locator(MultipleLocator(0.005))
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Fraud rate")
    ax.set_title("Fraud rate by merchant category")
    fig.tight_layout()
    return fig


def plot_weekly_fraud(table: pd.DataFrame) -> plt.Figure:
    """Figure 5: fraud transactions per week over the training period."""
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(table["week_start"], table["fraud"], color=FRAUD_COLOR, marker="o", markersize=3)
    partial = table[~table["full_week"]]
    ax.scatter(partial["week_start"], partial["fraud"], s=40, facecolor=SURFACE,
               edgecolor=FRAUD_COLOR, linewidth=1.5, zorder=3, label="partial week")
    ax.set_ylim(0, table["fraud"].max() * 1.3)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Fraud transactions")
    ax.set_xlabel("Week starting")
    ax.legend(loc="upper right")
    ax.set_title("Fraud transactions per week")
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def plot_distance(df: pd.DataFrame) -> plt.Figure:
    """Figure 6: customer-to-merchant distance per class, each class normalised to 100%."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    _class_density(ax, df, "distance_km", DISTANCE_BINS, fill=False)
    ax.legend(loc="upper left")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Distance customer to merchant (km)")
    ax.set_title("Customer-to-merchant distance, fraud vs genuine")
    fig.tight_layout()
    return fig


def plot_card_activity(cards: pd.DataFrame) -> plt.Figure:
    """Figure 7: histogram of transactions per card."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(cards["transactions"], bins=np.arange(0, cards["transactions"].max() + 100, 100),
            color=GENUINE_COLOR, edgecolor=SURFACE, linewidth=1)
    median = cards["transactions"].median()
    ax.axvline(median, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
    ax.text(median, ax.get_ylim()[1] * 0.97, f" median {median:,.0f}", color=TEXT_SECONDARY,
            fontsize=10, va="top")
    only_fraud = int((cards["fraud"] == cards["transactions"]).sum())
    first_bin = int((cards["transactions"] < 100).sum())
    ax.annotate(f"{only_fraud} cards with only\nfraud transactions", xy=(50, first_bin),
                xytext=(120, first_bin + ax.get_ylim()[1] * 0.18), fontsize=10, color=TEXT_SECONDARY,
                arrowprops={"arrowstyle": "-", "color": TEXT_SECONDARY, "linewidth": 1})
    ax.xaxis.set_major_formatter(FuncFormatter(_thousands))
    ax.grid(axis="x", visible=False)
    ax.set_xlabel(f"Transactions per card (train split, {len(cards):,} cards)")
    ax.set_ylabel("Cards")
    ax.set_title("Transactions per card")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------- notes

FIGURE_TITLES: dict[str, str] = {
    "01_class_balance": "Class imbalance",
    "02_amount_distribution": "Amount, fraud vs genuine",
    "03_fraud_rate_by_hour": "Fraud rate by hour of day",
    "04_fraud_rate_by_category": "Fraud rate by merchant category",
    "05_fraud_per_week": "Fraud per week",
    "06_distance": "Distance, customer to merchant",
    "07_transactions_per_card": "Transactions per card",
}
NIGHT_HOURS = (22, 23, 0, 1, 2, 3)


def _usd(x: float) -> str:
    return f"${x:,.2f}"


def _band_low(band: str) -> float:
    return float(band.strip("[)").split(",")[0])


def figure_notes(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One or two plain-language sentences per figure, with every number computed from ``tables``.

    Returns columns ``figure`` (file stem), ``title`` and ``observation``.
    """
    # 1. class balance
    cc = tables["eda_class_counts"].set_index("is_fraud")
    fraud, genuine = int(cc.loc[1, "count"]), int(cc.loc[0, "count"])
    n1 = (f"Fraud is {fraud:,} of {fraud + genuine:,} transactions ({fraud / (fraud + genuine):.2%}), about "
          f"{genuine / fraud:.0f} genuine transactions for every fraud. Predicting \"genuine\" every time would be "
          f"{genuine / (fraud + genuine):.2%} accurate, which is why PR-AUC is the primary metric.")

    # 2. amount
    ab = tables["eda_amount_by_class"].set_index("class")
    bands = tables["eda_amount_bands"].assign(low=lambda d: d["amount_band"].map(_band_low))
    in_range = bands[(bands["low"] >= 200) & (bands["low"] < 1500)]
    rate = bands.set_index("low")["fraud_rate"]
    top = bands[bands["low"] >= 1500]
    n2 = (f"The median fraud amount is {_usd(ab.loc['Fraud', '50%'])} against {_usd(ab.loc['Genuine', '50%'])} for genuine, "
          f"and {in_range['share_of_fraud'].sum():.1%} of fraud falls between $200 and $1,500, where the fraud rate reaches "
          f"{rate[500.0]:.1%} ($500-1,000) and {rate[1000.0]:.1%} ($1,000-1,500). The largest fraud is {_usd(ab.loc['Fraud', 'max'])}, "
          f"while {int((top['transactions'] - top['fraud']).sum()):,} genuine transactions exceed $1,500; another "
          f"{bands[bands['low'] < 50]['share_of_fraud'].sum():.1%} of fraud sits under $50.")

    # 3. hour
    h = tables["eda_fraud_rate_by_hour"].set_index("hour")
    night = h.loc[list(NIGHT_HOURS)]
    day = h.drop(index=list(NIGHT_HOURS))
    early = h.loc[[0, 1, 2, 3], "fraud_rate"]
    day_hours = day.loc[4:21, "fraud_rate"]
    n3 = (f"The fraud rate is {h.loc[22, 'fraud_rate']:.2%} at 22:00 and {h.loc[23, 'fraud_rate']:.2%} at 23:00, and "
          f"{early.min():.2%}-{early.max():.2%} from 00:00 to 03:00, against {day_hours.min():.2%}-{day_hours.max():.2%} in "
          f"hours 04-21. Hours 22:00-03:59 carry {night['transactions'].sum() / h['transactions'].sum():.1%} of transactions "
          f"but {night['fraud'].sum() / h['fraud'].sum():.1%} of fraud.")

    # 4. category
    c = tables["eda_fraud_rate_by_category"].sort_values("fraud_rate", ascending=False).reset_index(drop=True)
    t3 = c.head(3)
    names = ", ".join(f"{r.category} ({r.fraud_rate:.2%})" for r in t3.itertuples())
    n4 = (f"{names} have the highest fraud rates and together hold {t3['fraud'].sum() / c['fraud'].sum():.1%} of fraud from "
          f"{t3['transactions'].sum() / c['transactions'].sum():.1%} of transactions. The lowest, {c.iloc[-1]['category']} "
          f"({c.iloc[-1]['fraud_rate']:.2%}), is {c.iloc[0]['fraud_rate'] / c.iloc[-1]['fraud_rate']:.1f}x below the highest.")

    # 5. weekly
    w = tables["eda_weekly_fraud"]
    full = w[w["full_week"]]
    n5 = (f"Across {len(full)} full weeks, fraud ranges from {int(full['fraud'].min())} to {int(full['fraud'].max())} per week "
          f"(median {full['fraud'].median():.0f}). Its correlation with weekly transaction volume is "
          f"{full['transactions'].corr(full['fraud']):.2f}, so fraud counts are not simply proportional to activity.")

    # 6. distance
    d = tables["eda_distance_by_class"].set_index("class")
    gap = max(abs(d.loc["Fraud", q] - d.loc["Genuine", q]) for q in ("5%", "95%"))
    n6 = (f"Median distance is {d.loc['Fraud', '50%']:.2f} km for fraud and {d.loc['Genuine', '50%']:.2f} km for genuine, and "
          f"the 5th and 95th percentiles differ by at most {gap:.2f} km. On its own, distance does not separate the classes.")

    # 7. cards
    ca = tables["eda_card_activity"].set_index("group")
    hist = tables["eda_fraud_rate_by_card_history"]
    bursts = tables["eda_fraud_bursts"].set_index("stat")
    only = ca.loc["cards with only fraud"]
    if int(only["count"]):
        only_text = (f"{int(only['count'])} cards ({only['min']:.0f}-{only['max']:.0f} transactions each) "
                     "contain only fraud")
    else:
        only_text = "no card contains only fraud"
    n7 = (f"The {int(ca.loc['all cards', 'count'])} cards have a median of {ca.loc['all cards', '50%']:.0f} transactions, and "
          f"{only_text}. A transaction "
          f"among a card's first 5 is fraud {hist.iloc[0]['fraud_rate']:.2%} of the time, against {hist.iloc[-1]['fraud_rate']:.2%} "
          f"after its first 100; a fraud card has a median of {bursts.loc['50%', 'fraud']:.0f} fraud transactions spanning "
          f"{bursts.loc['50%', 'span_hours']:.1f} hours (90th percentile {bursts.loc['90%', 'span_hours']:.1f} hours).")

    notes = [n1, n2, n3, n4, n5, n6, n7]
    return pd.DataFrame({"figure": list(FIGURE_TITLES), "title": list(FIGURE_TITLES.values()), "observation": notes})


# ---------------------------------------------------------------------------- driver

def build_all(df: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], dict[str, plt.Figure]]:
    """Compute every EDA table and figure. Keys are the output file stems."""
    apply_style()
    overall = float(df[TARGET].mean())
    cards = card_activity_table(df)
    tables = {
        "eda_class_counts": class_counts_table(df),
        "eda_amount_by_class": amount_summary_table(df),
        "eda_amount_bands": amount_band_table(df),
        "eda_fraud_rate_by_hour": hourly_rate_table(df),
        "eda_fraud_rate_by_category": category_rate_table(df),
        "eda_weekly_fraud": weekly_fraud_table(df),
        "eda_distance_by_class": distance_summary_table(df),
        "eda_card_activity": card_activity_summary(cards),
        "eda_fraud_rate_by_card_history": history_position_table(df),
        "eda_fraud_bursts": fraud_burst_table(df)[["fraud", "span_hours"]].describe(
            percentiles=[0.25, 0.5, 0.75, 0.9]).rename_axis("stat").reset_index(),
    }
    tables["eda_figure_notes"] = figure_notes(tables)
    figures = {
        "01_class_balance": plot_class_counts(tables["eda_class_counts"]),
        "02_amount_distribution": plot_amount_distribution(df),
        "03_fraud_rate_by_hour": plot_hourly_rate(tables["eda_fraud_rate_by_hour"], overall),
        "04_fraud_rate_by_category": plot_category_rate(tables["eda_fraud_rate_by_category"], overall),
        "05_fraud_per_week": plot_weekly_fraud(tables["eda_weekly_fraud"]),
        "06_distance": plot_distance(df),
        "07_transactions_per_card": plot_card_activity(cards),
    }
    return tables, figures


def save_all(tables: dict[str, pd.DataFrame], figures: dict[str, plt.Figure],
             tables_dir: Path, figures_dir: Path) -> None:
    """Write tables as CSV and figures as PNG (150 dpi)."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(tables_dir / f"{name}.csv", index=False)
    for name, fig in figures.items():
        fig.savefig(figures_dir / f"{name}.png", dpi=DPI, bbox_inches="tight")
    logger.info("Wrote %d tables to %s and %d figures to %s",
                len(tables), tables_dir, len(figures), figures_dir)

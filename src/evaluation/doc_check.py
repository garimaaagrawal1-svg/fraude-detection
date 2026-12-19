"""Independent check of the numbers in the Phase 1 documents against ``results/tables/*.csv``.

This module does not share code with the generator. It reads the finished markdown, extracts every
number, and looks for it in the CSV files:

- numbers inside a table are matched against the CSV named in that table's ``Source:`` line;
- numbers in prose are matched against all CSV values (numeric cells and numbers inside text cells);
- a number matches if it equals a CSV value rounded to the number of decimals written (and, for a
  percentage, if it equals 100 x a CSV value);
- derived values (a difference or a sum) are recomputed here from the CSVs;
- counts quoted in sentences (features, inputs, rows) are checked against the CSVs and the code;
- small integers up to 10 and four-digit years are skipped, and a short list of documented constants
  (seed, split sizes, phase boundaries) is allowed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import SEED
from src.data.split import VAL_FRAC
from src.features.basic import SPARKOV_BASIC
from src.features.build import ENGINEERED_FEATURES
from src.features.temporal import NIGHT_END_HOUR, NIGHT_START_HOUR
from src.models.baselines import MODELS, STRATEGIES, SUBSAMPLE_ROWS

TOKEN = re.compile(r"(?<![\w.])([-+]?\$?\d[\d,]*(?:\.\d+)?)(%|x)?(?!\w)")
DATE = re.compile(r"\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}:\d{2})?")
LINK_TARGET = re.compile(r"\]\([^)]*\)")
HEADING_NUMBER = re.compile(r"^(#+\s+)(?:Slide\s+)?\d+(?:\.\d+)*[.:]?\s+")
SOURCE_FILE = re.compile(r"`([\w]+\.csv)`")
FIGURE_PATH = re.compile(r"`(results/figures/[\w/]+\.png)`")

REVIEW_DATE = "2026-11-24"
MATURE_MIN_HISTORY = 100


@dataclass
class Token:
    raw: str
    value: float
    decimals: int
    percent: bool


@dataclass
class DocReport:
    name: str
    numbers: int = 0
    skipped: int = 0
    matched_global: int = 0
    matched_scoped: int = 0
    tables: list[tuple[str, int]] = field(default_factory=list)
    claims: list[tuple[str, str, str, bool]] = field(default_factory=list)
    mismatches: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------- tokens

def tokens_in(text: str) -> list[Token]:
    """Numbers in ``text`` (dates and link targets are removed first)."""
    text = LINK_TARGET.sub("]()", DATE.sub(" ", text))
    out = []
    for m in TOKEN.finditer(text):
        raw = m.group(1).rstrip(",")
        digits = raw.lstrip("+-$").replace(",", "")
        if not digits:
            continue
        sign = -1.0 if raw.startswith("-") and not m.group(2) else 1.0  # a minus sign must match a negative CSV value
        out.append(Token(raw=raw + (m.group(2) or ""), value=sign * float(digits),
                         decimals=len(digits.split(".")[1]) if "." in digits else 0, percent=m.group(2) == "%"))
    return out


def is_trivial(t: Token) -> bool:
    """Small integers (up to 10) and four-digit years are not worth matching."""
    plain = t.raw.lstrip("+-$").replace(",", "")
    if t.percent or t.decimals or "," in t.raw:
        return False
    return abs(t.value) <= 10 or (len(plain) == 4 and 1900 <= t.value <= 2100)


# ---------------------------------------------------------------------------- known values

class Known:
    """Numbers found in the CSV files, with tolerance-based lookup.

    - ``plain``: every number a plain token may equal (numeric cells, numbers inside text cells, constants);
    - ``fractions``: numeric cells and derived fractions, which a percent token may equal after x 100;
    - ``percent``: percentages already written as percentages (in text cells, or documented percent constants).
    """

    def __init__(self, plain, fractions=(), percent=()) -> None:
        self.plain = np.sort(np.array(list(plain), dtype="float64"))
        self.frac100 = np.sort(np.array(list(fractions), dtype="float64")) * 100
        self.percent = np.sort(np.array(list(percent), dtype="float64"))

    @staticmethod
    def _near(arr: np.ndarray, x: float, tol: float) -> bool:
        i = int(np.searchsorted(arr, x - tol))
        return i < len(arr) and arr[i] <= x + tol

    def matches(self, t: Token) -> bool:
        tol = 0.5 * 10 ** -t.decimals + 1e-9
        if t.percent:
            return self._near(self.frac100, t.value, tol) or self._near(self.percent, t.value, tol)
        return self._near(self.plain, t.value, tol)


def table_known(df: pd.DataFrame) -> Known:
    """Build a :class:`Known` from one table: numeric cells, and numbers written inside text cells."""
    plain, fractions, percent = [], [], []
    for col in df.columns:
        s = df[col].dropna()
        if pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s):
            plain.extend(s.astype(float))
            fractions.extend(s.astype(float))
        else:
            for text in s.astype(str):
                for tok in tokens_in(text):
                    (percent if tok.percent else plain).append(tok.value)
    return Known(plain, fractions, percent)


def merge(parts: list[Known]) -> Known:
    """Union of several :class:`Known` objects."""
    return Known(np.concatenate([k.plain for k in parts]), np.concatenate([k.frac100 for k in parts]) / 100,
                 np.concatenate([k.percent for k in parts]))


def date_strings(tables: dict[str, pd.DataFrame]) -> set[str]:
    out = set()
    for df in tables.values():
        for col in df.select_dtypes(exclude="number").columns:
            for text in df[col].dropna().astype(str):
                out.update(DATE.findall(text))
    return out


def derived_values(t: dict[str, pd.DataFrame]) -> dict[str, tuple[float, str]]:
    """Quantities the documents quote that are differences or sums of CSV values, recomputed here."""
    feat = t["p1_features"]
    all_rows = feat[feat["eval_rows"] == "all test rows"]
    basic = all_rows[(all_rows["feature_set"] == "basic") & (all_rows["threshold_rule"] == "val_best_f1")].iloc[0]
    eng = all_rows[(all_rows["feature_set"] == "basic+engineered") & (all_rows["threshold_rule"] == "val_best_f1")].iloc[0]
    imp = t["p1_feature_importance"]
    summary = t["data_summary"]

    def rows(dataset: str, splits: tuple[str, ...]) -> float:
        return float(summary[(summary["dataset"] == dataset) & summary["split"].isin(splits)]["rows"].sum())

    out = {
        "Sparkov training file rows": (rows("sparkov", ("train", "val")), "data_summary.csv: Sparkov train + val rows"),
        "ULB total rows": (rows("ulb", ("train", "val", "test")), "data_summary.csv: ULB train + val + test rows"),
        "Rows in p1_baselines.csv": (len(t["p1_baselines"]), "number of rows of p1_baselines.csv"),
        "PR-AUC gain from engineered features": (eng["pr_auc"] - basic["pr_auc"],
                                                 "p1_features.csv: basic+engineered minus basic, pr_auc, all test rows"),
        "Engineered share of average gain": (imp.loc[imp["group"] == "engineered", "gain_share"].sum(),
                                             "p1_feature_importance.csv: sum of gain_share over engineered features"),
        "Engineered share of total gain": (imp.loc[imp["group"] == "engineered", "total_gain_share"].sum(),
                                           "p1_feature_importance.csv: sum of total_gain_share over engineered features"),
    }
    return out


def code_constants() -> dict[str, tuple[float, str]]:
    """Numbers fixed by the project code or rules rather than by results."""
    return {
        "seed": (SEED, "src.config.SEED"),
        "validation share (%)": (VAL_FRAC * 100, "src.data.split.VAL_FRAC"),
        "ULB train share (%)": (100 - 2 * VAL_FRAC * 100, "ULB split 70/15/15: 100 minus validation and test shares"),
        "KNN/SVM subsample rows": (SUBSAMPLE_ROWS, "src.models.baselines.SUBSAMPLE_ROWS"),
        "long-history threshold": (MATURE_MIN_HISTORY, "src.run_features.MATURE_MIN_HISTORY"),
        "night start hour": (NIGHT_START_HOUR, "src.features.temporal.NIGHT_START_HOUR"),
        "night end hour": (NIGHT_END_HOUR, "src.features.temporal.NIGHT_END_HOUR"),
        "basic features": (len(SPARKOV_BASIC), "len(src.features.basic.SPARKOV_BASIC)"),
        "engineered features": (len(ENGINEERED_FEATURES), "len(src.features.build.ENGINEERED_FEATURES)"),
        "temporal window (hours)": (24, "24-hour window in src.features.temporal"),
        "Python version": (3.11, "CLAUDE.md: Python 3.11"),
        "Python found on the machine": (3.14, "observed with `py -0` at setup (Python 3.14.5)"),
        "phase boundary 25%": (25, "CLAUDE.md: phases P1 to P4"),
        "phase boundary 50%": (50, "CLAUDE.md: phases P1 to P4"),
        "phase boundary 75%": (75, "CLAUDE.md: phases P1 to P4"),
    }


def count_claims(t: dict[str, pd.DataFrame]) -> list[tuple[str, str, str, tuple]]:
    """(document kind, name, regex, expected captures) for counts quoted in sentences.

    The document kind is ``review`` or ``slides``; each claim is checked only in that document and
    must be found there, so a reworded sentence is reported instead of silently skipped.
    """
    base, agents, summary, unseen = t["p1_baselines"], t["p1_agents"], t["data_summary"], t["p1_unseen_cards"]
    rule = base[base["threshold_rule"] == "val_best_f1"]
    combos = len(rule[rule["dataset"] == "sparkov"])
    ulb_test = int(summary[(summary["dataset"] == "ulb") & (summary["split"] == "test")]["fraud"].iloc[0])
    uv, ut = unseen[unseen["split"] == "val"].iloc[0], unseen[unseen["split"] == "test"].iloc[0]

    def inputs(agent: str) -> int:
        return int(agents[agents["agent"] == agent]["n_inputs"].iloc[0])

    n_basic, n_eng = len(SPARKOV_BASIC), len(ENGINEERED_FEATURES)

    def rate(dataset: str, split: str) -> str:  # fraud / rows, not the stored fraud_rate column
        row = summary[(summary["dataset"] == dataset) & (summary["split"] == split)].iloc[0]
        return f"{100 * row['fraud'] / row['rows']:.2f}%"

    imp = t["p1_feature_importance"]
    eng_mask = imp["group"] == "engineered"
    top_all = imp.loc[imp["gain_share"].idxmax()]
    top_eng = imp[eng_mask].loc[imp[eng_mask]["gain_share"].idxmax()]
    top_eng_total = imp[eng_mask].loc[imp[eng_mask]["total_gain_share"].idxmax()]
    share = f"{100 * imp[eng_mask]['gain_share'].sum():.1f}%"
    share_total = f"{100 * imp[eng_mask]['total_gain_share'].sum():.1f}%"
    beh_imp = t["p1_agent_importance"]
    beh_top = beh_imp[beh_imp["agent"] == "behaviour"].sort_values("gain_share").iloc[-1]
    pc = lambda x, d=1: f"{100 * x:.{d}f}%"  # noqa: E731
    return [
        ("review", "fraud rates (train)", r"Fraud is (\d+\.\d+%) of Sparkov training rows and (\d+\.\d+%) of ULB training rows",
         (rate("sparkov", "train"), rate("ulb", "train"))),
        ("review", "fraud rate drift", r"falls from (\d+\.\d+%) in validation to (\d+\.\d+%) in test", (rate("sparkov", "val"), rate("sparkov", "test"))),
        ("review", "validation share", r"last (\d+%) of its period", (f"{100 * VAL_FRAC:.0f}%",)),
        ("review", "seen-card fraud rates", r"seen in training is (\d+\.\d+%) \(validation\) and (\d+\.\d+%) \(test\)",
         (pc(uv["fraud_rate_seen_cards"], 2), pc(ut["fraud_rate_seen_cards"], 2))),
        ("review", "engineered gain shares", r"Engineered features hold (\d+\.\d+%) of average gain and (\d+\.\d+%) of total gain", (share, share_total)),
        ("review", "top features", r"top feature overall by average gain is (\w+) \((\d+\.\d+%)\); the top engineered feature is (\w+) \((\d+\.\d+%)\) "
                                   r"by average gain and (\w+) \((\d+\.\d+%)\) by total gain",
         (top_all["feature"], pc(top_all["gain_share"]), top_eng["feature"], pc(top_eng["gain_share"]),
          top_eng_total["feature"], pc(top_eng_total["total_gain_share"]))),
        ("review", "isolation forest rank", r"top input \((\w+), (\d+\.\d+%) of average gain\)", (beh_top["feature"], pc(beh_top["gain_share"]))),
        ("slides", "fraud rate (slides)", r"only (\d+\.\d+%) of Sparkov training rows", (rate("sparkov", "train"),)),
        ("slides", "fraud rate shift (slide 2)", r"shifts between periods \((\d+\.\d+%) in validation, (\d+\.\d+%) in test\)",
         (rate("sparkov", "val"), rate("sparkov", "test"))),
        ("slides", "fraud rate drift (slides)", r"drops from (\d+\.\d+%) in validation to (\d+\.\d+%) in test", (rate("sparkov", "val"), rate("sparkov", "test"))),
        ("slides", "validation share (slides)", r"last (\d+%) of the training period", (f"{100 * VAL_FRAC:.0f}%",)),
        ("slides", "engineered share (slides)", r"Engineered features carry (\d+\.\d+%) of average gain; top engineered: (\w+)", (share, top_eng["feature"])),
        # --- counts ---

        ("review", "basic features", r"basic feature set has (\d+) features", (n_basic,)),
        ("review", "engineered features", r"adds (\d+) engineered features", (n_eng,)),
        ("review", "baseline rows", r"has (\d+) rows \((\d+) datasets \u00d7 (\d+) model and strategy combinations \u00d7 (\d+) threshold rules\)",
         (len(base), base["dataset"].nunique(), combos, base["threshold_rule"].nunique())),
        ("review", "behaviour inputs", r"behaviour agent\*\* uses (\d+) inputs", (inputs("behaviour"),)),
        ("review", "temporal inputs", r"temporal agent\*\* uses (\d+) inputs", (inputs("temporal"),)),
        ("review", "ULB test frauds", r"ULB test set has (\d+) fraud cases", (ulb_test,)),
        ("review", "unseen cards", r"In validation, ([\d,]+) rows come from (\d+) cards absent from training, and in test ([\d,]+) rows from (\d+) cards",
         (f"{int(uv['rows_on_unseen_cards']):,}", int(uv["unseen_cards"]), f"{int(ut['rows_on_unseen_cards']):,}", int(ut["unseen_cards"]))),
        ("slides", "features", r"(\d+) basic features and (\d+) engineered", (n_basic, n_eng)),
        ("slides", "grid size", r"(\d+) classifiers \u00d7 (\d+) imbalance strategies", (len(MODELS), len(STRATEGIES))),
        ("slides", "behaviour inputs", r"Behaviour agent \((\d+) inputs", (inputs("behaviour"),)),
        ("slides", "temporal inputs", r"Temporal agent \((\d+) inputs", (inputs("temporal"),)),
        ("slides", "ULB test frauds", r"test has (\d+) frauds", (ulb_test,)),
        ("slides", "unseen cards", r"all (\d+) validation and (\d+) test rows on unseen cards",
         (int(uv["rows_on_unseen_cards"]), int(ut["rows_on_unseen_cards"]))),
    ]


# ---------------------------------------------------------------------------- the check

def _is_separator(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped) and set(stripped) <= set("|-: ")


def check_document(name: str, text: str, tables: dict[str, pd.DataFrame], root: Path, *, constants: dict | None = None,
                   derived_map: dict | None = None, claims: list | None = None, review_date: str = REVIEW_DATE) -> DocReport:
    """Check one document (``name`` ending in ``slides.md`` is the slide outline); mismatches go in the report.

    The keyword arguments let a later phase supply its own constants, derived values, count claims and date; the
    defaults are the Phase 1 ones.
    """
    rep = DocReport(name)
    per_file = {k: table_known(df) for k, df in tables.items()}
    constants = code_constants() if constants is None else constants
    derived = [v for v, _ in (derived_values(tables) if derived_map is None else derived_map).values()]
    extra = Known([v for v, _ in constants.values()] + derived, derived,
                  [v for k, (v, _) in constants.items() if "%" in k])
    global_known = merge([*per_file.values(), extra])
    all_dates = date_strings(tables) | {review_date}

    lines = text.splitlines()
    scope: list[str] | None = None
    in_fence = False
    last_nonblank_was_table = False
    table_cells: dict[str, int] = {}
    for i, line in enumerate(lines):
        n = i + 1
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence or not stripped:
            continue
        if stripped.startswith("Source:"):
            scope = []
            for fname in SOURCE_FILE.findall(stripped):
                if fname[:-4] in tables:
                    scope.append(fname[:-4])
                else:
                    rep.mismatches.append(f"line {n}: source file {fname} does not exist in results/tables")
            last_nonblank_was_table = False
            continue
        is_table = stripped.startswith("|")
        if not is_table and last_nonblank_was_table:
            scope = None  # a table ended; the next table needs its own Source line
        last_nonblank_was_table = is_table
        for path in FIGURE_PATH.findall(line):
            if not (root / path).exists():
                rep.mismatches.append(f"line {n}: figure file {path} does not exist")
        if is_table and _is_separator(line):
            continue
        header_row = is_table and i + 1 < len(lines) and _is_separator(lines[i + 1])
        body = HEADING_NUMBER.sub(r"\1", line) if line.startswith("#") else line
        scoped = is_table and bool(scope) and not header_row
        allowed_dates = date_strings({k: tables[k] for k in scope}) if scoped else all_dates
        for d in DATE.findall(body):
            if d not in allowed_dates:
                rep.mismatches.append(f"line {n}: date {d} not found in {', '.join(scope) if scoped else 'any CSV'}")
        for tok in tokens_in(body):
            rep.numbers += 1
            if is_trivial(tok):
                rep.skipped += 1
            elif scoped:
                if any(per_file[k].matches(tok) for k in scope):
                    rep.matched_scoped += 1
                    for k in scope:
                        table_cells[k] = table_cells.get(k, 0) + 1
                else:
                    rep.mismatches.append(f"line {n}: {tok.raw} not found in {', '.join(scope)}: {stripped[:90]}")
            elif global_known.matches(tok):
                rep.matched_global += 1
            else:
                rep.mismatches.append(f"line {n}: {tok.raw} not found in any CSV: {stripped[:90]}")
    rep.tables = sorted(table_cells.items())

    kind = "slides" if name.endswith("slides.md") else "review"
    for claim_kind, claim, pattern, expected in (count_claims(tables) if claims is None else claims):
        if claim_kind != kind:
            continue
        found = list(re.finditer(pattern, text))
        if not found:
            rep.claims.append((claim, "(sentence not found)", ", ".join(map(str, expected)), False))
            rep.mismatches.append(f"count claim '{claim}': the sentence was not found, so it could not be checked")
        for m in found:
            same = all(str(g) == str(e) for g, e in zip(m.groups(), expected))
            rep.claims.append((claim, ", ".join(m.groups()), ", ".join(map(str, expected)), same))
            if not same:
                rep.mismatches.append(f"count claim '{claim}': document says {m.groups()}, expected {expected}")
    return rep


def render_report(reports: list[DocReport], tables: dict[str, pd.DataFrame], *, title: str = "Phase 1 number check",
                  command: str = "python -m src.run_docs", constants: dict | None = None, derived_map: dict | None = None) -> str:
    """Markdown report of the check (no timestamps, so it is reproducible)."""
    ok = not any(r.mismatches for r in reports)
    constants = code_constants() if constants is None else constants
    derived_map = derived_values(tables) if derived_map is None else derived_map
    lines = [f"# {title}\n", f"**Result: {'PASS' if ok else 'FAIL'}**. Generated by `{command}`; "
             "see `src/evaluation/doc_check.py` for the rules.\n",
             "## Summary\n", "| Document | Numbers found | Skipped (up to 10, years) | Matched in a table's source CSV | Matched in any CSV or allowed constant | Mismatches |",
             "|---|---|---|---|---|---|"]
    for r in reports:
        lines.append(f"| `{r.name}` | {r.numbers} | {r.skipped} | {r.matched_scoped} | {r.matched_global} | {len(r.mismatches)} |")
    lines += ["", "## Mismatches\n"]
    all_mis = [f"- `{r.name}`, {m}" for r in reports for m in r.mismatches]
    lines += all_mis or ["None. Every number in both documents was found in the CSV files (or is an allowed constant listed below)."]
    lines += ["", "## Tables checked against their source file\n", "| Document | Source CSV | Numbers matched |", "|---|---|---|"]
    for r in reports:
        lines += [f"| `{r.name}` | `{k}.csv` | {n} |" for k, n in r.tables]
    lines += ["", "## Counts quoted in sentences\n", "| Document | Claim | In document | Expected | OK |", "|---|---|---|---|---|"]
    for r in reports:
        lines += [f"| `{r.name}` | {c} | {got} | {exp} | {'yes' if same else 'NO'} |" for c, got, exp, same in r.claims]
    lines += ["", "## Derived values (recomputed from the CSVs)\n", "| Quantity | Value | How |", "|---|---|---|"]
    lines += [f"| {k} | {v:,.0f} | {how} |" if abs(v) >= 1000 or float(v).is_integer() else f"| {k} | {v:.6f} | {how} |"
              for k, (v, how) in derived_map.items()]
    lines += ["", "## Constants allowed without a CSV\n", "| Constant | Value | Source |", "|---|---|---|"]
    lines += [f"| {k} | {v:g} | {how} |" for k, (v, how) in constants.items()]
    lines += ["", "## Limits of this check\n",
              "- A number matches if it equals a CSV value rounded to the digits written. A number with few digits (a percentage "
              "with one or two decimals, a whole number) can match an unrelated CSV value by coincidence, so the rates, shares and "
              "counts quoted in sentences are also checked by the explicit claims above, whose expected values are computed "
              "independently from the CSVs and the code.",
              "- The documents are generated from the CSVs, and `tests/test_docs.py` requires that the files on disk equal that "
              "output, and that deliberately corrupted copies of both documents are flagged.",
              "- The check shows that each number exists in the results and that quoted claims agree with them. It does not "
              "judge whether a sentence interprets the numbers well; that is for the reader of Section 5 of the review."]
    return "\n".join(lines) + "\n"

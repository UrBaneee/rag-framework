"""How many of V1's 119 answers a dirty table changes, computed without a model.

The reference calculation is V1's own question templates
(``scripts/generate_h1_holdout.py``, read and imported, never run as a script),
applied to the table after one of four treatments:

0 nothing    values not in the clean table's written form are not recognised;
1 obvious    blanks skipped, text stripped and lower-cased;
2 careful    also repeated spaces, currency text, every date form, exact copies;
3 best       also the unit-price rule: tenfold amounts divided, blanks estimated.

A value counts as wrong as V1's factual-accuracy score counts it: no number in
the answer within 1% of it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inject  # noqa: E402

LEVELS = ("nothing", "obvious", "careful", "best")


def prepare(rows: list[dict], level: str):
    """The table a calculation sees after the treatment of ``level``."""
    import pandas as pd

    step = LEVELS.index(level)
    df = pd.DataFrame(rows)
    text = {c: df[c] for c in inject.TEXT_COLUMNS}
    revenue, date = df["revenue"], df["date"]
    if step >= 1:
        revenue = revenue.str.strip()
        text = {c: s.str.strip().str.lower() for c, s in text.items()}
    if step >= 2:
        text = {c: s.str.replace(r"\s+", " ", regex=True) for c, s in text.items()}
        revenue = revenue.str.replace(r"USD|\$|,|\s", "", regex=True)
        date = pd.to_datetime(date, format="mixed", errors="coerce")
    else:
        date = pd.to_datetime(date, format="%Y-%m-%d", errors="coerce")
    for column, series in text.items():
        if step >= 1:  # back to the spelling the questions use
            names = {v.lower(): v for v in _NAMES[column]}
            series = series.map(lambda v: names.get(v, v))
        df[column] = series
    df["revenue"] = pd.to_numeric(revenue, errors="coerce")
    df["units"], df["rep_id"], df["date"] = df["units"].astype(int), df["rep_id"].astype(int), date
    if step >= 2:
        df = df.drop_duplicates().reset_index(drop=True)
    if step >= 3:
        each = df["revenue"] / df["units"]
        typical = df["product"].map(each.groupby(df["product"]).median())
        df.loc[each > 3 * typical, "revenue"] /= 10
        blank = df["revenue"].isna()
        df.loc[blank, "revenue"] = (df["units"] * typical)[blank].round(2)
    df["quarter"], df["year"] = df["date"].dt.quarter, df["date"].dt.year
    return df


_NAMES: dict[str, list[str]] = {}


def matches(truth: float, answer: float, strict: bool) -> bool:
    """``src/eval/metrics.py`` ``_numbers_match``; strict allows rounding only."""
    return abs(answer - truth) <= (0.005 if strict else max(abs(truth) * 0.01, 0.005))


def load_questions(maeda: Path) -> list[tuple]:
    """``(case id, build function, parameters, truth)`` for the 119 questions."""
    sys.dont_write_bytecode = True  # nothing is written into the MAEDA repository
    sys.path.insert(0, str(maeda / "scripts"))
    import generate_h1_holdout as h1

    _NAMES.update(region=h1.REGIONS, product=h1.PRODUCTS, channel=h1.CHANNELS)
    manifest = json.loads((maeda / "tests/eval/h1_holdout_manifest.json").read_text())
    cases_file = maeda / "tests/eval/h1_holdout_test.json"
    if inject.file_sha256(cases_file) != manifest["cases_sha256"]:
        raise SystemExit("the question file is not the manifest's")
    out = []
    for case in json.loads(cases_file.read_text()):
        source = manifest["case_provenance"][case["id"]]
        params = json.loads(source["params"][len(source["template"]):])
        out.append((case["id"], getattr(h1, source["template"])()[1], params, case["ground_truth"]))
    return out


def score(questions: list[tuple], df) -> dict:
    wrong = {False: [], True: []}
    lost = 0.0
    for case_id, build, params, truth in questions:
        try:
            answers = [float(v) for v in build(df, params)[1].values() if v == v]
        except (KeyError, IndexError, ValueError):
            answers = []
        for strict in (False, True):
            hit = sum(any(matches(float(v), a, strict) for a in answers) for v in truth.values())
            if hit < len(truth):
                wrong[strict].append(case_id)
            if not strict:
                lost += 1 - hit / len(truth)
    return {"wrong": len(wrong[False]), "not_exact": len(wrong[True]), "score_lost": round(lost, 1),
            "wrong_ids": wrong[False]}


def measure(questions: list[tuple], clean: list[dict], entries: list[dict]) -> dict:
    out = {}
    for name, kinds in [("clean", ())] + [(k, (k,)) for k in inject.KINDS] + [("all", inject.KINDS)]:
        rows = inject.replay(clean, entries, kinds)
        out[name] = {level: score(questions, prepare(rows, level)) for level in LEVELS}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maeda", required=True, type=Path)
    ap.add_argument("--spec", required=True, type=Path)
    ap.add_argument("--data", required=True, type=Path, help="the directory inject.py wrote")
    ap.add_argument("--extra-seeds", type=int, default=0, help="also the all-together case with other seeds")
    args = ap.parse_args(argv)
    questions = load_questions(args.maeda)
    clean = inject.read_rows(args.maeda / "data/truth/sales_data_clean.csv")
    record = json.loads((args.data / "record.json").read_text())
    if inject.file_sha256(args.data / "sales_data.csv") != record["dirty_csv_sha256"]:
        raise SystemExit("the dirty table is not the recorded one")
    result = {"questions": len(questions), "by_kind": measure(questions, clean, record["entries"])}
    spec = json.loads(args.spec.read_text())
    seeds = []
    for k in range(1, args.extra_seeds + 1):
        rows = inject.replay(clean, inject.pick(clean, {**spec, "seed": spec["seed"] + k}))
        seeds.append({level: score(questions, prepare(rows, level))["wrong"] for level in LEVELS})
    result["all_with_other_seeds"] = seeds
    (args.data / "measure.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"{'kind':13}" + "".join(f"{level:>16}" for level in LEVELS) + "   wrong (not exact)")
    for name, levels in result["by_kind"].items():
        print(f"{name:13}" + "".join(f"{v['wrong']:>9} ({v['not_exact']:>3})  " for v in levels.values()))
    print("score lost (all):", {level: v["score_lost"] for level, v in result["by_kind"]["all"].items()})
    for s in seeds:
        print("other seed:", s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Compare an experiment with its reference date by date, with a block bootstrap over dates.

Reads the per-date scores that `numerai-run --diagnose local` logs to `workspace/logs/*.log`
(`Numerai Diagnostics per date - <date>: corrV4=<ncorr> bmc=<nbmc>`), finds the runs of each model
by its `Model Name:` line, and the seed of each run by the `random_state=<seed>` that occurs most
often in it (Setup sets every random_state from RANDOM_SEED). A model with several runs at one
seed is taken at its latest one. Runs are paired by seed; only the dates that every run scored
are used, before `--holdout-from` by default, or from it on with `--holdout`.

Per date the objective is the Metric, 8 * ncorr + 32 * nbmc (`--objective metric`), or the run's
per-era Sharpe of ncorr (`--objective sharpe`). `delta` is the experiment minus the reference,
averaged over the paired seeds. Its uncertainty comes from a circular block bootstrap over the
dates (blocks of 12 weekly dates, about the 60-day overlap of the targets), which covers the
sampling of market regimes on top of the seed noise of the paired runs.

Run from the repository root:
  python .claude/skills/numerai-autoresearch/scripts/compare_runs.py \
    --experiment 20261201090000 --reference 20261130120000 --holdout-from 2025-12-05
  python .claude/skills/numerai-autoresearch/scripts/compare_runs.py \
    --suggest-holdout-from --reference 20261130120000
"""

# Code structure, to keep when editing this file:
# - Write code as small functions whose names state exactly what each does
#   (e.g. `extract_zip_safely`, `report_unused_runtime_dependencies`).
# - Keep code and functions short, concise, understandable and readable to a single SWE
#   reviewing: roughly under 30 lines, one responsibility each. No long monolithic functions.
# - Why: the code is audited personally by its maintainer.

import argparse
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

PER_DATE = re.compile(
    r'Numerai Diagnostics per date - (\S+): corrV4=(\S+) bmc=(\S+)'
)
MODEL_NAME = re.compile(r'Model Name: (\d{14})\s*$', re.MULTILINE)
RANDOM_STATE = re.compile(r'random_state=(\d+)')
BLOCK_DATES = 12
RESAMPLES = 5000
HOLDOUT_DATES = 52


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--experiment', help='timestamp of the experiment')
    parser.add_argument(
        '--reference',
        nargs='+',
        required=True,
        help='timestamp(s) of the current best, or of the baseline replicates',
    )
    parser.add_argument(
        '--holdout-from', help='first held-out date, YYYY-mm-dd'
    )
    parser.add_argument('--holdout', action='store_true')
    parser.add_argument(
        '--objective', choices=['metric', 'sharpe'], default='metric'
    )
    parser.add_argument('--suggest-holdout-from', action='store_true')
    parser.add_argument(
        '--logs-dir', type=Path, default=Path('workspace/logs')
    )
    return parser.parse_args()


def read_per_date_scores(text: str) -> pd.DataFrame:
    rows = [(d, float(n), float(b)) for d, n, b in PER_DATE.findall(text)]
    frame = pd.DataFrame(rows, columns=['date', 'ncorr', 'nbmc'])
    return frame.drop_duplicates('date', keep='last').set_index('date')


def run_seed(text: str) -> int | None:
    seeds = Counter(RANDOM_STATE.findall(text))
    return int(seeds.most_common(1)[0][0]) if seeds else None


def collect_runs(logs_dir: Path, models: list[str]) -> dict[int, pd.DataFrame]:
    runs = {}
    for path in sorted(logs_dir.glob('*.log')):
        text = path.read_text(errors='replace')
        names = MODEL_NAME.findall(text)
        if not names or names[0] not in models:
            continue
        scores = read_per_date_scores(text)
        seed = run_seed(text)
        if len(scores) and seed is not None:
            runs[seed] = scores
    return runs


def common_dates(
    runs: list[dict[int, pd.DataFrame]], seeds: list[int]
) -> list[str]:
    dates = None
    for by_seed in runs:
        for seed in seeds:
            index = set(by_seed[seed].index)
            dates = index if dates is None else dates & index
    return sorted(dates or [])


def select_dates(
    dates: list[str], holdout_from: str | None, holdout: bool
) -> list[str]:
    if holdout_from is None:
        return dates
    if holdout:
        return [date for date in dates if date >= holdout_from]
    return [date for date in dates if date < holdout_from]


def per_date_objective(
    scores: pd.DataFrame, dates: list[str], objective: str
) -> np.ndarray:
    frame = scores.loc[dates]
    if objective == 'metric':
        return (8 * frame['ncorr'] + 32 * frame['nbmc']).to_numpy()
    return frame['ncorr'].to_numpy()


def block_bootstrap_indices(n: int, rng: np.random.Generator) -> np.ndarray:
    blocks = int(np.ceil(n / BLOCK_DATES))
    starts = rng.integers(0, n, size=(RESAMPLES, blocks))
    offsets = np.arange(BLOCK_DATES)
    indices = (starts[:, :, None] + offsets) % n
    return indices.reshape(RESAMPLES, -1)[:, :n]


def statistic(values: np.ndarray, objective: str) -> np.ndarray:
    if objective == 'metric':
        return values.mean(axis=-1)
    return values.mean(axis=-1) / values.std(axis=-1, ddof=1)


def paired_deltas(
    pairs: list[tuple[np.ndarray, np.ndarray]],
    objective: str,
    indices: np.ndarray | None,
) -> np.ndarray:
    deltas = []
    for experiment, reference in pairs:
        if indices is not None:
            experiment, reference = experiment[indices], reference[indices]
        deltas.append(
            statistic(experiment, objective) - statistic(reference, objective)
        )
    return np.mean(deltas, axis=0)


def build_pairs(
    args: argparse.Namespace,
    dates: list[str],
    experiment: dict,
    reference: dict,
    seeds: list[int],
) -> list:
    return [
        (
            per_date_objective(experiment[seed], dates, args.objective),
            per_date_objective(reference[seed], dates, args.objective),
        )
        for seed in seeds
    ]


def report_comparison(
    args: argparse.Namespace, dates: list[str], pairs: list, seeds: list[int]
) -> None:
    rng = np.random.default_rng(0)
    resampled = paired_deltas(
        pairs, args.objective, block_bootstrap_indices(len(dates), rng)
    )
    per_seed = [paired_deltas([pair], args.objective, None) for pair in pairs]
    low, high = np.percentile(resampled, [5, 95])
    part = 'held-out' if args.holdout else 'in-loop'
    print(
        f'{part} dates: {len(dates)}, {dates[0]} to {dates[-1]}; objective: {args.objective}'
    )
    print(
        'per seed delta: '
        + ', '.join(f'{s}: {d:+.6f}' for s, d in zip(seeds, per_seed))
    )
    print(
        f'delta={paired_deltas(pairs, args.objective, None):+.6f} se={resampled.std():.6f}'
        f' interval90=[{low:+.6f}, {high:+.6f}] p_positive={(resampled > 0).mean():.3f}'
    )


def suggest_holdout_from(reference: dict[int, pd.DataFrame]) -> None:
    dates = sorted(
        set.intersection(*(set(scores.index) for scores in reference.values()))
    )
    print(dates[-HOLDOUT_DATES])


def compare(
    args: argparse.Namespace, experiment: dict, reference: dict
) -> None:
    seeds = sorted(set(experiment) & set(reference))
    if not seeds:
        raise SystemExit(
            'no seed with per-date scores for both experiment and reference'
        )
    dates = select_dates(
        common_dates([experiment, reference], seeds),
        args.holdout_from,
        args.holdout,
    )
    if len(dates) < 2 * BLOCK_DATES:
        raise SystemExit(f'only {len(dates)} common dates')
    report_comparison(
        args,
        dates,
        build_pairs(args, dates, experiment, reference, seeds),
        seeds,
    )


def main() -> None:
    args = parse_args()
    reference = collect_runs(args.logs_dir, args.reference)
    if args.suggest_holdout_from:
        suggest_holdout_from(reference)
        return
    if not args.experiment:
        raise SystemExit('--experiment is required')
    compare(args, collect_runs(args.logs_dir, [args.experiment]), reference)


if __name__ == '__main__':
    main()

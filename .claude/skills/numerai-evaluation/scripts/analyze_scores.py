"""Attribution statistics for Numerai live scores around model-change events.

Input: a long-format CSV from `numerai-scores --format csv` (columns model, round,
round_date, metric, day, value, percentile, ...) covering the family of models plus
one or more reference models (e.g. integration_test, v6_lgbm_jupiter60), and an
events CSV with columns date,id,scope,label (date: ISO 8601 UTC date-time; scope: all | target | retrain | <model>).

Prints a markdown report: coverage, noise floor, regime exposure, before/after tests
for family-wide events (family vs reference), difference-in-differences tests for
model-specific events (model vs rest of family), the gap of each model to a control
model, and a biweekly table. Only final scores are used unless --include-partial.

Usage: python analyze_scores.py --scores scores.csv --events events.csv \
    [--models again bail ...] --reference integration_test v6_lgbm_jupiter60 [--metric neutral_bmc] [--corr-metric neutral_corr] \
    [--control again] [--since 2025-08-01] [--window 42] [--include-partial]
"""

import argparse
import sys

import numpy as np
import pandas as pd

HORIZON_DAYS = {'v2_corr20': 20, 'mmc': 20, 'fnc_v3': 20, 'cort20': 20, 'corr_w_meta_model': 1,
                'corr60': 60, 'mmc60': 60, 'bmc': 60, 'corj60': 60,
                'neutral_corr': 60, 'neutral_mmc': 60, 'neutral_bmc': 60}
# Scoring days are business days; a block this long in calendar days is ~1 independent observation
BLOCK_CALENDAR_DAYS = {20: 28, 60: 84, 1: 7}


def load_scores(path: str, include_partial: bool, since: str | None) -> pd.DataFrame:
    scores = pd.read_csv(path, parse_dates=['round_date'])
    scores['date'] = scores['round_date'].dt.tz_convert(None)  # staking close, UTC
    scores = scores.sort_values('day').drop_duplicates(['model', 'round', 'metric'], keep='last')
    horizon = scores['metric'].map(HORIZON_DAYS).fillna(20)
    scores['final'] = scores['day'] >= horizon
    if not include_partial:
        scores = scores[scores['final']]
    if since:
        scores = scores[scores['date'] >= pd.Timestamp(since)]
    return scores


def wide(scores: pd.DataFrame, metric: str, field: str = 'value') -> pd.DataFrame:
    subset = scores[scores['metric'] == metric]
    return subset.pivot_table(index='date', columns='model', values=field, aggfunc='mean').sort_index()


def block_sigma(series: pd.Series, block_days: int) -> float:
    blocks = series.dropna().resample(f'{block_days}D').mean().dropna()
    return float(blocks.std()) if len(blocks) > 2 else float('nan')


def window_mean(series: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> tuple[float, int]:
    values = series[(series.index >= start) & (series.index < end)].dropna()
    return (float(values.mean()) if len(values) else float('nan')), len(values)


def delta_test(series: pd.Series, when: pd.Timestamp, window: int, sigma: float, block_days: int) -> dict:
    before, n_before = window_mean(series, when - pd.Timedelta(days=window), when)
    after, n_after = window_mean(series, when, when + pd.Timedelta(days=window))
    blocks = max(window / block_days, 1.0)
    se = np.sqrt(2) * sigma / np.sqrt(blocks)
    delta = after - before
    return {'before': before, 'after': after, 'delta': delta, 'z': delta / se if se > 0 else np.nan,
            'n_before': n_before, 'n_after': n_after}


def fmt(value: float, scale: float = 1000) -> str:
    return 'nan' if pd.isna(value) else f'{value * scale:+.1f}'


def verdict(z: float) -> str:
    if pd.isna(z):
        return 'insufficient data'
    return 'likely real' if abs(z) >= 2 else ('suggestive' if abs(z) >= 1 else 'within noise')


def read_events(path: str) -> pd.DataFrame:
    events = pd.read_csv(path)
    # ISO 8601 UTC date-times (experiments log note timestamps), compared with round staking close
    events['date'] = pd.to_datetime(events['date'], utc=True, format='ISO8601').dt.tz_convert(None)
    return events.sort_values('date')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scores', required=True)
    parser.add_argument('--events', required=True)
    parser.add_argument('--models', nargs='+', help='Family models (default: every model that is not a reference)')
    parser.add_argument('--reference', nargs='+', required=True, help='Regime reference model(s); first is primary')
    parser.add_argument('--metric', default='bmc', help='Attribution metric (default bmc)')
    parser.add_argument('--corr-metric', default='v2_corr20', help='Correlation metric for regime checks')
    parser.add_argument('--control', help='Control model to compare every other model against')
    parser.add_argument('--since')
    parser.add_argument('--window', type=int, default=42, help='Days before/after an event')
    parser.add_argument('--include-partial', action='store_true')
    args = parser.parse_args()

    scores = load_scores(args.scores, args.include_partial, args.since)
    events = read_events(args.events)
    references = args.reference
    reference = references[0]
    family = sorted(args.models or set(scores['model']) - set(references))
    metric, corr_metric = args.metric, args.corr_metric
    block_days = BLOCK_CALENDAR_DAYS[HORIZON_DAYS.get(metric, 20)]
    values = wide(scores, metric)
    corr = wide(scores, corr_metric)
    family_mean = values[family].mean(axis=1)
    out = []

    out.append(f'# Attribution report — metric `{metric}` (x1000), regime via `{corr_metric}` of `{reference}`\n')
    out.append(f'Final scores only: {not args.include_partial}. Window ±{args.window} days. '
               f'Independent block ≈ {block_days} calendar days.\n')

    out.append('## Coverage\n\n| model | first | last | rounds | last final round date |\n|---|---|---|---|---|')
    for model in family + references:
        rows = scores[(scores['model'] == model) & (scores['metric'] == metric)]
        if len(rows):
            out.append(f"| {model} | {rows['round'].min()} | {rows['round'].max()} | {rows['round'].nunique()} | "
                       f"{rows['date'].max():%Y-%m-%dT%H:%M:%SZ} |")

    sigmas = {m: block_sigma(values[m], block_days) for m in family if m in values}
    sigma = float(np.nanmedian(list(sigmas.values())))
    out.append(f'\n## Noise floor\n\nMedian std of {block_days}-day block means of `{metric}`: **{fmt(sigma)}** '
               f'(per model: ' + ', '.join(f'{m} {fmt(s)}' for m, s in sigmas.items()) + '). '
               'A window mean differs by noise alone with roughly this std / sqrt(blocks).\n')

    out.append('## Regime exposure\n\n| model | rho(corr, ref corr) | beta | rho(pct, ref pct) |\n|---|---|---|---|')
    corr_pct = wide(scores, corr_metric, 'percentile')
    for model in family:
        pair = corr[[model, reference]].dropna()
        pct = corr_pct[[model, reference]].dropna()
        if len(pair) > 10:
            beta = np.polyfit(pair[reference], pair[model], 1)[0]
            out.append(f'| {model} | {pair[model].corr(pair[reference]):+.2f} | {beta:+.2f} | '
                       f'{pct[model].corr(pct[reference]):+.2f} |')
    out.append('\nPercentiles swing with the crowd: a strongly negative rho(pct) with near-zero rho(corr) '
               'means percentile moves are regime artefacts — attribute on values, not percentiles.\n')

    ref_corr = corr[reference] if reference in corr else pd.Series(dtype=float)
    sigma_ref = block_sigma(ref_corr, BLOCK_CALENDAR_DAYS[HORIZON_DAYS.get(corr_metric, 20)])
    out.append('## Family-wide events (family mean vs regime reference)\n')
    out.append('| event | date | label | family before→after | Δ | z | reference corr Δ | verdict |\n|---|---|---|---|---|---|---|---|')
    for _, event in events[events['scope'].isin(['all', 'target'])].iterrows():
        fam = delta_test(family_mean, event['date'], args.window, sigma, block_days)
        ref = delta_test(ref_corr, event['date'], args.window, sigma_ref, block_days)
        regime_note = ' (regime moved too)' if abs(ref['z']) >= 2 else ''
        out.append(f"| {event['id']} | {event['date']:%Y-%m-%dT%H:%M:%SZ} | {event['label'][:70]} | {fmt(fam['before'])}→{fmt(fam['after'])} | "
                   f"{fmt(fam['delta'])} | {fam['z']:+.1f} | {fmt(ref['delta'])} | {verdict(fam['z'])}{regime_note} |")

    out.append('\n## Model-specific events (difference-in-differences vs rest of family)\n')
    out.append('| event | date | model | label | (model − others) before→after | Δ | z | verdict |\n|---|---|---|---|---|---|---|---|')
    for _, event in events[events['scope'].isin(family)].iterrows():
        model = event['scope']
        others = values[[m for m in family if m != model]].mean(axis=1)
        gap = values[model] - others
        test = delta_test(gap, event['date'], args.window, block_sigma(gap, block_days), block_days)
        out.append(f"| {event['id']} | {event['date']:%Y-%m-%dT%H:%M:%SZ} | {model} | {event['label'][:60]} | "
                   f"{fmt(test['before'])}→{fmt(test['after'])} | {fmt(test['delta'])} | {test['z']:+.1f} | {verdict(test['z'])} |")

    if args.control and args.control in values:
        # Latest family-wide change/retrain that already has enough scored rounds after it
        scored = values[args.control].dropna().index
        candidates = [d for d in events[events['scope'].isin(['all', 'retrain'])]['date']
                      if (scored >= d).sum() >= 10]
        start = max(candidates) if candidates else values.index.min()
        out.append(f'\n## Gap to control `{args.control}` since the latest family-wide change/retrain '
                   f'with ≥10 scored rounds ({start:%Y-%m-%dT%H:%M:%SZ})\n')
        out.append('| model | mean gap | n | z | verdict |\n|---|---|---|---|---|')
        for model in family:
            if model == args.control:
                continue
            gap = (values[model] - values[args.control])
            recent = gap[gap.index >= start].dropna()
            gap_sigma = block_sigma(gap, block_days)
            blocks = max((recent.index.max() - recent.index.min()).days / block_days, 1.0) if len(recent) else 1.0
            z = recent.mean() / (gap_sigma / np.sqrt(blocks)) if len(recent) and gap_sigma > 0 else np.nan
            out.append(f'| {model} | {fmt(recent.mean())} | {len(recent)} | {z:+.1f} | {verdict(z)} |')

    out.append(f'\n## Biweekly mean `{metric}` (x1000)\n')
    table = values[family].copy()
    table['FAMILY'] = family_mean
    for ref_model in references:
        if ref_model in values:
            table[f'{ref_model}'] = values[ref_model]
    if reference in corr:
        table[f'{reference} {corr_metric}'] = corr[reference]
    biweekly = (table.resample('2W-MON').mean() * 1000).round(1)
    biweekly.index = biweekly.index.date
    out.append(biweekly.to_markdown())
    sys.stdout.write('\n'.join(out) + '\n')


if __name__ == '__main__':
    main()

"""Performance plots annotated with model-change events.

Input: long-format CSV from `numerai-scores --format csv` and an events CSV (date: ISO 8601 UTC date-time) with
columns date,id,scope,label where scope is
  all      family-wide code/config change (dashed line, circled id)
  target   scoring/training target or data-version change (blue dotted line)
  retrain  retrain without further detail (triangle marker)
  <model>  change specific to that model (lettered marker in its panel)

Writes to --out-dir:
  performance_annotated.png  regime panel (family means vs reference) + one panel per
                             model (30-day rolling means of two metrics) + event key
  <control>_full_history.png whole live history of the control model vs reference

Usage: python plot_scores.py --scores scores.csv --events events.csv \
    --models again bail ... --reference integration_test [--control again] \
    [--metrics v2_corr20 bmc] [--since 2025-08-01] [--out-dir workspace/analysis]
"""

import argparse
import textwrap
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, GREY, INK, INK2, SURFACE = '#2a78d6', '#eb6834', '#8a8984', '#0b0b0b', '#52514e', '#fcfcfb'
EVENT_LINE, TARGET_INK = '#6f6e69', '#1c5cab'
HORIZON_DAYS = {'v2_corr20': 20, 'mmc': 20, 'fnc_v3': 20, 'corr60': 60, 'mmc60': 60, 'bmc': 60, 'corj60': 60,
                'neutral_corr': 60, 'neutral_mmc': 60, 'neutral_bmc': 60}
plt.rcParams.update({
    'font.size': 10, 'axes.edgecolor': '#c9c8c3', 'axes.labelcolor': INK2, 'xtick.color': INK2,
    'ytick.color': INK2, 'axes.facecolor': SURFACE, 'figure.facecolor': SURFACE,
    'axes.spines.top': False, 'axes.spines.right': False, 'grid.color': '#e6e5e0',
})


def load(path: str) -> pd.DataFrame:
    scores = pd.read_csv(path, parse_dates=['round_date'])
    scores['date'] = scores['round_date'].dt.tz_convert(None)  # staking close, UTC
    return scores.sort_values('day').drop_duplicates(['model', 'round', 'metric'], keep='last')


def series(scores: pd.DataFrame, model: str, metric: str) -> pd.Series:
    rows = scores[(scores['model'] == model) & (scores['metric'] == metric)]
    return rows.groupby('date')['value'].mean().sort_index()


def rolling(values: pd.Series, days: int = 30) -> pd.Series:
    values = values.dropna().sort_index()
    if values.empty:
        return values
    smooth = values.rolling(f'{days}D', min_periods=5).mean()
    smooth[values.index.to_series().diff().dt.days > 10] = np.nan  # break lines across gaps
    return smooth


def decorate(axis, events: pd.DataFrame, start, end) -> None:
    axis.axhline(0, color='#9b9a95', lw=0.8)
    axis.grid(axis='y', lw=0.6)
    axis.set_xlim(start, end)
    axis.xaxis.set_major_locator(mdates.MonthLocator(bymonth=None if (end - start).days < 800 else [1, 4, 7, 10]))
    axis.xaxis.set_major_formatter(mdates.DateFormatter('%b\n%Y'))
    axis.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:+.3f}' if v else '0'))
    for _, event in events.iterrows():
        if event['scope'] == 'all':
            axis.axvline(event['date'], color=EVENT_LINE, lw=0.9, ls=(0, (4, 3)), zorder=0)
        elif event['scope'] == 'target':
            axis.axvline(event['date'], color=BLUE, lw=1.0, ls=(0, (1, 2)), zorder=0, alpha=0.8)


def shade_partial(axis, end, metric: str) -> None:
    days = HORIZON_DAYS.get(metric, 20)
    axis.axvspan(end - pd.Timedelta(days=days * 7 // 5), end, color='#e9e8e4', zorder=-1, lw=0)


def read_events(path: str) -> pd.DataFrame:
    events = pd.read_csv(path)
    # ISO 8601 UTC date-times (experiments log note timestamps), compared with round staking close
    events['date'] = pd.to_datetime(events['date'], utc=True, format='ISO8601').dt.tz_convert(None)
    return events.sort_values('date')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scores', required=True)
    parser.add_argument('--events', required=True)
    parser.add_argument('--models', nargs='+', required=True)
    parser.add_argument('--reference', required=True)
    parser.add_argument('--control')
    parser.add_argument('--metrics', nargs=2, default=['v2_corr20', 'bmc'])
    parser.add_argument('--since', default=None)
    parser.add_argument('--out-dir', type=Path, default=Path('workspace/analysis'))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    scores = load(args.scores)
    events = read_events(args.events)
    first, second = args.metrics
    start = pd.Timestamp(args.since) if args.since else scores['date'].min()
    end = scores['date'].max() + pd.Timedelta(days=3)
    plotted = events[(events['date'] >= start) & (events['date'] <= end)]

    n = len(args.models)
    figure = plt.figure(figsize=(15, 3.3 * (n + 1) + 6))
    grid = figure.add_gridspec(n + 3, 1, height_ratios=[1.3] + [1] * n + [0.05, 0.25 * (len(plotted) + 4) / 4 + 0.6], hspace=0.38)
    axes = [figure.add_subplot(grid[i, 0]) for i in range(n + 1)]
    for axis in axes[2:]:
        axis.sharey(axes[1])

    top = axes[0]
    family = scores[scores['model'].isin(args.models) & (scores['date'] >= start)]
    family_means = family.groupby(['date', 'metric'])['value'].mean().unstack()
    reference = rolling(series(scores, args.reference, first))
    top.plot(reference.index, reference, color=GREY, lw=2, label=f'{args.reference} {first} (regime reference)')
    for metric, colour in [(first, BLUE), (second, ORANGE)]:
        if metric in family_means:
            smooth = rolling(family_means[metric])
            top.plot(smooth.index, smooth, color=colour, lw=2, label=f'Family mean {metric}')
    decorate(top, plotted, start, end)
    shade_partial(top, end, second)
    top.set_title(f'Family vs regime reference — 30-day rolling means by round date (grey band: {second} not final yet)',
                  loc='left', color=INK, fontsize=12, fontweight='bold', pad=26)
    low, high = top.get_ylim()
    retrains = plotted[plotted['scope'] == 'retrain']
    if len(retrains):
        top.scatter(retrains['date'], [low + 0.1 * (high - low) * 0.3] * len(retrains), marker='^', s=46, color=INK2, zorder=5, label='Retrain')
    top.legend(loc='upper left', frameon=False, ncol=4, fontsize=9)
    for _, event in plotted.iterrows():
        if event['scope'] == 'all':
            top.text(event['date'], high, str(event['id']), ha='center', va='bottom', fontsize=10, fontweight='bold', color=INK,
                     bbox=dict(boxstyle='circle,pad=0.25', fc='white', ec=EVENT_LINE, lw=0.8))
        elif event['scope'] == 'target':
            top.text(event['date'], low + 0.22 * (high - low), str(event['id']), ha='center', va='bottom', fontsize=8.5,
                     fontweight='bold', color=TARGET_INK, bbox=dict(boxstyle='round,pad=0.2', fc='white', ec=BLUE, lw=0.8))

    for index, model in enumerate(args.models):
        axis = axes[index + 1]
        for metric, colour in [(first, BLUE), (second, ORANGE)]:
            values = series(scores, model, metric)
            values = values[values.index >= start]
            smooth = rolling(values)
            axis.plot(smooth.index, smooth, color=colour, lw=2, label=metric)
        decorate(axis, plotted, start, end)
        shade_partial(axis, end, second)
        recent = scores[(scores['model'] == model) & (scores['date'] >= start)]
        means = recent.groupby('metric')['value'].mean()
        summary = ', '.join(f'{m} {means[m]:+.4f}' for m in (first, second) if m in means)
        axis.set_title(f'{model}   ·   mean over the period: {summary}', loc='left', color=INK, fontsize=11, fontweight='bold')
        for _, event in plotted[plotted['scope'] == model].iterrows():
            axis.axvline(event['date'], color=INK2, lw=1.2, ymin=0, ymax=0.08)
            axis.annotate(str(event['id']), (event['date'], 0.02), xycoords=('data', 'axes fraction'), ha='center', va='bottom',
                          fontsize=10, fontweight='bold', color=INK, xytext=(0, 10), textcoords='offset points',
                          bbox=dict(boxstyle='round,pad=0.2', fc='#f0efec', ec=INK2, lw=0.8))
        if index == 0:
            axis.legend(loc='upper left', frameon=False, ncol=2, fontsize=9)
        if index < n - 1:
            plt.setp(axis.get_xticklabels(), visible=False)

    key = figure.add_subplot(grid[n + 2, 0])
    key.axis('off')
    sections = [('Family-wide changes (dashed lines)', plotted['scope'] == 'all'),
                ('Target / data-version changes (blue dotted lines)', plotted['scope'] == 'target'),
                ('Retrains (triangles)', plotted['scope'] == 'retrain'),
                ('Model-specific changes (lettered markers)', ~plotted['scope'].isin(['all', 'target', 'retrain']))]
    lines = []
    for title, mask in sections:
        if mask.any():
            lines += ['', title] + [f"  {row['id']}. {row['date']:%Y-%m-%dT%H:%M:%SZ} [{row['scope']}] {textwrap.shorten(str(row['label']), 130)}"
                                     for _, row in plotted[mask].iterrows()]
    key.text(0, 1, '\n'.join(lines[1:]), va='top', ha='left', family='monospace', fontsize=8.6, color=INK)
    figure.savefig(args.out_dir / 'performance_annotated.png', dpi=110, bbox_inches='tight')
    plt.close(figure)

    if args.control:
        figure, axis = plt.subplots(figsize=(15, 4.5))
        control_start = scores.loc[scores['model'] == args.control, 'date'].min()
        for metric, colour in [(first, BLUE), (second, ORANGE)]:
            smooth = rolling(series(scores, args.control, metric))
            axis.plot(smooth.index, smooth, color=colour, lw=2, label=metric)
        smooth = rolling(series(scores, args.reference, first))
        smooth = smooth[smooth.index >= control_start]
        axis.plot(smooth.index, smooth, color=GREY, lw=1.5, label=f'{args.reference} {first}')
        decorate(axis, events[events['scope'] == 'target'], control_start, end)
        high = axis.get_ylim()[1]
        for i, (_, event) in enumerate(events[events['scope'] == 'target'].iterrows()):
            axis.text(event['date'], high * (1 if i % 2 == 0 else 0.86), ' ' + textwrap.shorten(str(event['label']), 40),
                      fontsize=8.5, va='top', color=TARGET_INK)
        axis.set_title(f'{args.control} — full live history (30-day rolling means; scores are against the payout target of the time)',
                       loc='left', fontweight='bold', color=INK)
        axis.legend(frameon=False, loc='lower left', ncol=3, fontsize=9)
        figure.savefig(args.out_dir / f'{args.control}_full_history.png', dpi=110, bbox_inches='tight')
        plt.close(figure)


if __name__ == '__main__':
    main()

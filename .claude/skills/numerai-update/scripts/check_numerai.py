"""Collect recent Numerai tournament/data and numerapi changes, plus model training dates.

Prints a markdown digest of machine-readable sources:
  1. Payout & main-target history of the Classic tournament (numerapi `list_rounds`,
     `roundScoreConfigs` with `isPayout`) — change points and the current configuration
  2. Dataset versions (`list_datasets`) and the benchmark models of the latest version
  3. Forum announcements (https://forum.numer.ai/c/announcements/8) since --since
  4. Blog posts incl. "Numerai Monthly" (https://blog.numer.ai/rss/) since --since
  5. numerapi: locked version vs PyPI releases, CHANGELOG entries newer than the locked one
  6. Model files in --models-dir with their modification (= training) times

Usage: python check_numerai.py [--since 2026-06-01] [--shrubbery ../shrubbery] [--models-dir workspace/models]
"""

import argparse
import html
import io
import json
import re
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pyarrow.parquet as pq
from numerapi import NumerAPI

FORUM = 'https://forum.numer.ai'
BLOG_RSS = 'https://blog.numer.ai/rss/'
PYPI = 'https://pypi.org/pypi/numerapi/json'
CHANGELOG = 'https://raw.githubusercontent.com/numerai/numerapi/master/CHANGELOG.md'


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={'User-Agent': 'numerai-update-skill'})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def text(fragment: str, limit: int = 400) -> str:
    plain = re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', html.unescape(fragment))).strip()
    return plain[:limit] + ('…' if len(plain) > limit else '')


def payout_history(napi: NumerAPI) -> list[str]:
    rounds = sorted(napi.list_rounds(), key=lambda r: r['number'])
    lines, previous = [], None
    for round_ in rounds:
        payout = sorted(f"{c['displayName']}×{c['defaultMultiplier']:g} ({c['totalScoreDays']}d)"
                        for c in round_['roundScoreConfigs'] if c.get('isPayout'))
        signature = (round_['target'], tuple(payout))
        if signature != previous:
            lines.append(f"| {round_['number']} | {round_['openTime']:%Y-%m-%d} | {round_['target']} | {', '.join(payout) or '—'} |")
            previous = signature
    current = rounds[-1]
    header = [f"Current round {current['number']} (open {current['openTime']:%Y-%m-%dT%H:%M:%SZ}): "
              f"target `{current['target']}`.\n", '| from round | open date | main target | payout scores × multiplier |',
              '|---|---|---|---|']
    return header + lines


def datasets(napi: NumerAPI) -> list[str]:
    files = napi.list_datasets()
    versions = sorted({f.split('/')[0] for f in files if '/' in f}, key=lambda v: [int(x) for x in re.findall(r'\d+', v)])
    latest = versions[-1]
    url = napi.raw_query('query($f:String!){dataset(filename:$f)}', {'f': f'{latest}/live_benchmark_models.parquet'})['data']['dataset']
    benchmarks = [c for c in pq.read_schema(io.BytesIO(fetch(url))).names if c not in ('id', 'era', 'data_type', 'numerai_ticker', 'date')]
    return [f'Versions: {", ".join(versions)} — latest **{latest}**.', f'Benchmark models in {latest}: {", ".join(benchmarks)}']


def forum(since: datetime) -> list[str]:
    topics = json.loads(fetch(f'{FORUM}/c/announcements/8.json'))['topic_list']['topics']
    lines = []
    for topic in sorted(topics, key=lambda t: t['created_at'], reverse=True):
        created = datetime.fromisoformat(topic['created_at'].replace('Z', '+00:00'))
        if created < since:
            continue
        first = json.loads(fetch(f"{FORUM}/t/{topic['id']}.json"))['post_stream']['posts'][0]
        lines.append(f"- {created:%Y-%m-%d} [{topic['title']}]({FORUM}/t/{topic['id']}) "
                     f"(replies {topic['posts_count'] - 1}, last {topic['last_posted_at'][:10]}): {text(first['cooked'])}")
    return lines or ['- none']


def blog(since: datetime) -> list[str]:
    feed = fetch(BLOG_RSS).decode()
    lines = []
    for item in re.findall(r'<item>(.*?)</item>', feed, re.S):
        title = re.search(r'<title>(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?</title>', item, re.S).group(1)
        link = re.search(r'<link>(.*?)</link>', item).group(1)
        published = datetime.strptime(re.search(r'<pubDate>(.*?)</pubDate>', item).group(1), '%a, %d %b %Y %H:%M:%S %Z').replace(tzinfo=timezone.utc)
        if published >= since:
            lines.append(f'- {published:%Y-%m-%d} [{html.unescape(title)}]({link})')
    return lines or ['- none']


def numerapi_status(shrubbery: Path) -> list[str]:
    lock = (shrubbery / 'uv.lock').read_text() if (shrubbery / 'uv.lock').exists() else ''
    match = re.search(r'name = "numerapi"\nversion = "([^"]+)"', lock)
    locked = match.group(1) if match else 'unknown'
    releases = json.loads(fetch(PYPI))['releases']
    dated = sorted((files[0]['upload_time'][:10], version) for version, files in releases.items() if files)
    lines = [f'Locked in shrubbery: **{locked}**; latest on PyPI: **{dated[-1][1]}** ({dated[-1][0]}).',
             'Recent releases: ' + ', '.join(f'{v} ({d})' for d, v in dated[-6:]), '', 'CHANGELOG entries newer than the locked version:']
    changelog = fetch(CHANGELOG).decode()
    for section in re.split(r'\n(?=## \[)', changelog):
        version = re.match(r'## \[([^\]]+)\]', section)
        if not version:
            continue
        if version.group(1) == locked:
            break
        lines.append(section.strip())
    if lines[-1].endswith('locked version:'):
        lines.append('- none')
    return lines


def model_files(models_dir: Path) -> list[str]:
    files = [f for f in sorted(models_dir.glob('*')) if f.is_file()] if models_dir.exists() else []
    if not files:
        return [f'No model files in {models_dir}']
    rows = [f'| {f.name} | {datetime.fromtimestamp(f.stat().st_mtime, timezone.utc):%Y-%m-%dT%H:%M:%SZ} | {f.stat().st_size / 1e9:.2f} GB |'
            for f in files]
    lines = ['| file | last written (mtime, UTC) | size |', '|---|---|---|', *rows]
    mtimes = [f.stat().st_mtime for f in files]
    if len(files) > 1 and max(mtimes) - min(mtimes) < 600:
        # Training the models takes hours each; all files written within minutes means a bulk rewrite
        lines.append('\n**Warning:** all model files were written within 10 minutes of each other — likely a bulk '
                     're-serialization/copy, not training. Do not use these times as training dates.')
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--since', help='Earliest announcement date (default: 180 days ago)')
    parser.add_argument('--shrubbery', type=Path, default=Path('../shrubbery'))
    parser.add_argument('--models-dir', type=Path, default=Path('workspace/models'))
    args = parser.parse_args()
    since = (datetime.fromisoformat(args.since).replace(tzinfo=timezone.utc) if args.since
             else datetime.now(timezone.utc) - timedelta(days=180))
    napi = NumerAPI()
    sections = [
        ('Payout and main-target history (API)', lambda: payout_history(napi)),
        ('Datasets (API)', lambda: datasets(napi)),
        (f'Forum announcements since {since:%Y-%m-%d}', lambda: forum(since)),
        (f'Blog posts since {since:%Y-%m-%d}', lambda: blog(since)),
        ('numerapi', lambda: numerapi_status(args.shrubbery)),
        ('Model files', lambda: model_files(args.models_dir)),
    ]
    output = [f'# Numerai update digest — {datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}']
    for title, build in sections:
        try:
            body = build()
        except Exception as error:  # one unreachable source must not hide the others
            body = [f'**Failed:** {error!r} — check this source manually.']
        output += ['', f'## {title}', '', *body]
    print('\n'.join(output))


if __name__ == '__main__':
    main()

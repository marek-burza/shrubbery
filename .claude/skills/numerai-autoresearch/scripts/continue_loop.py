"""Stop hook of the numerai-autoresearch skill: sends a stalled experiment loop back to work.

On long tasks Claude Opus 5.5 reports progress as it works, and some of those reports end the
turn with text and no tool call. In an unattended loop the work stops there until the user
returns. This hook sends such a turn back, as recommended in
https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/prompting-claude-opus-5-5#unattended-agentic-runs

It lets the turn end when:
- the loop is not running in this session: `workspace/autoresearch.session` is missing or names
  another session (before setup is done, after wrap-up, in any other session);
- background work is in flight or a wake-up is scheduled, since its completion wakes the session;
- the last message states a blocker on a line starting with `BLOCKED:`;
- it has already sent the loop back MAX_NUDGES times in a row without a new `run.log`, so that a
  loop that is genuinely stuck ends and can be reviewed.

Hook input (JSON on stdin) and output (JSON on stdout) are those of Claude Code's Stop event.
"""

import json
import os
import sys
from pathlib import Path

MAX_NUDGES = 3

REASON = (
    'The experiment loop is still running and nothing is in flight. If an experiment has finished, '
    'add its model note and clean up, then start the next experiment. If something outside the '
    "experiment's script blocks you, say what it is on a line starting with BLOCKED:. If the user "
    'asked you to stop, run Wrap-up.'
)


def main() -> None:
    event = json.load(sys.stdin)
    session = event.get('session_id') or ''
    project = Path(os.environ.get('CLAUDE_PROJECT_DIR') or event.get('cwd') or '.')
    marker = project / 'workspace' / 'autoresearch.session'
    nudges = project / 'workspace' / 'autoresearch.nudges'

    try:
        running = bool(session) and marker.read_text().strip() == session
    except OSError:
        running = False
    if not running:
        return
    if event.get('background_tasks') or event.get('session_crons'):
        return
    message = event.get('last_assistant_message') or ''
    if any(line.lstrip().startswith('BLOCKED:') for line in message.splitlines()):
        return

    try:
        progress = (project / 'run.log').stat().st_mtime_ns
    except OSError:
        progress = 0
    try:
        state = json.loads(nudges.read_text())
    except (OSError, ValueError):
        state = {}
    same = state.get('session') == session and state.get('progress') == progress
    count = state.get('count', 0) if same else 0

    if count >= MAX_NUDGES:
        message = f'numerai-autoresearch: stalled {count} times in a row without a new run.log, left stopped for review'
        print(json.dumps({'systemMessage': message}))
        return
    nudges.write_text(json.dumps({'session': session, 'progress': progress, 'count': count + 1}))
    print(json.dumps({'decision': 'block', 'reason': REASON}))


if __name__ == '__main__':
    main()

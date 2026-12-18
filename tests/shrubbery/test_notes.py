import base64
import itertools
import os
from pathlib import Path

import pytest
from click import unstyle
from typer.testing import CliRunner

from shrubbery import notes

STORE = Path("models/notes.data")
BODY = "  Uses `numerai` models, \"quoted\" and 'single'.\n\n**Why:** test\n\n"


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SHRUBBERY_KEY", new_key())
    return tmp_path / STORE


def new_key() -> str:
    return base64.b64encode(os.urandom(32)).decode()


def invoke(*args: str, stdin: str | None = None):
    return CliRunner().invoke(notes.app, list(args), input=stdin)


def run(*args: str, stdin: str | None = None):
    return invoke("--store", str(STORE), *args, stdin=stdin)


SECONDS = itertools.count(10)


def add(summary: str, body: str = BODY) -> str:
    timestamp = f"202603040506{next(SECONDS)}"
    result = run("add", "--timestamp", timestamp, summary, stdin=body)
    assert result.exit_code == 0, result.output
    return result.stdout.strip()


def test_round_trip(store: Path) -> None:
    first = add("Live models in the sibling project")
    second = add("No em dashes")

    listed = run("list").stdout.splitlines()
    assert listed == [
        f"{first} Live models in the sibling project",
        f"{second} No em dashes",
    ]
    assert run("show", first).stdout == BODY


def test_store_is_encrypted(store: Path) -> None:
    add("Plainly visible summary")

    data = store.read_bytes()
    assert b"Plainly visible summary" not in data
    assert b"numerai" not in data
    assert b"SQLite format 3" not in data


def test_wrong_key_fails(store: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    add("Secret")
    monkeypatch.setenv("SHRUBBERY_KEY", new_key())

    result = run("list")
    assert result.exit_code == 1
    assert "wrong SHRUBBERY_KEY" in result.stderr


def test_malformed_key_fails(store: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHRUBBERY_KEY", "not a key")

    result = run("list")
    assert result.exit_code == 1
    assert "openssl rand -base64 32" in result.stderr


@pytest.mark.parametrize(
    ("summary", "body"),
    [
        ("Multi\nline", BODY),
        (" ", BODY),
        ("Summary", "  \n"),
    ],
)
def test_invalid_note_is_rejected(store: Path, summary: str, body: str) -> None:
    result = run("add", summary, stdin=body)
    assert result.exit_code == 1
    assert not store.exists()


def test_default_timestamp_is_now(store: Path) -> None:
    result = run("add", "Now", stdin=BODY)
    assert result.exit_code == 0, result.output
    timestamp = result.stdout.strip()

    assert notes.is_timestamp(timestamp)
    assert run("list").stdout == f"{timestamp} Now\n"


def test_timestamp_option(store: Path) -> None:
    result = run("add", "--timestamp", "20260102030405", "Old", stdin=BODY)
    assert result.exit_code == 0, result.output
    assert result.stdout == "20260102030405\n"
    later = add("New")

    assert run("list").stdout.splitlines() == [
        "20260102030405 Old",
        f"{later} New",
    ]
    assert run("show", "20260102030405").stdout == BODY
    duplicate = run("add", "--timestamp", "20260102030405", "X", stdin=BODY)
    assert duplicate.exit_code == 1
    assert "already exists" in duplicate.stderr
    assert run("delete", "20260102030405").exit_code == 0
    assert run("list").stdout == f"{later} New\n"


@pytest.mark.parametrize(
    "timestamp",
    [
        "2026-01-02",
        "2026-01-02T03:04:05Z",
        "2026-01-02T03:04:05.000000Z",
        "2026-01-02T03:04:05.1Z",
        "now",
        "202601020304",
        "20260102030405000000",
        "20261302030405",
    ],
)
def test_invalid_timestamp_is_rejected(store: Path, timestamp: str) -> None:
    result = run("add", "--timestamp", timestamp, "X", stdin=BODY)
    assert result.exit_code == 1
    assert not store.exists()


def test_delete(store: Path) -> None:
    kept = add("Kept")
    removed = add("Removed")

    assert run("delete", removed).exit_code == 0
    assert run("list").stdout.splitlines() == [f"{kept} Kept"]
    assert run("show", removed).exit_code == 1
    assert run("delete", removed).exit_code == 1


def test_store_option(tmp_path: Path, store: Path) -> None:
    custom = tmp_path / "elsewhere" / "memory.data"
    result = invoke("--store", str(custom), "add", "Moved", stdin=BODY)
    assert result.exit_code == 0, result.output

    assert set(custom.parent.iterdir()) == {
        custom,
        custom.with_suffix(".lock"),
    }
    assert not store.parent.exists()
    assert run("list").stdout == ""
    listed = invoke("--store", str(custom), "list").stdout
    assert listed.endswith(" Moved\n")


@pytest.mark.parametrize("args", [["list"], ["add", "No store"]])
def test_store_is_required(tmp_path: Path, store: Path, args: list[str]) -> None:
    result = invoke(*args, stdin=BODY)
    assert result.exit_code == 2
    assert "--store" in unstyle(result.stderr)
    assert list(tmp_path.iterdir()) == []

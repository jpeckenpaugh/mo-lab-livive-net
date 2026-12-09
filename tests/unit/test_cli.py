"""CLI surface tests for the command skeleton and implemented commands."""

from __future__ import annotations

import re

from typer.testing import CliRunner

from modelops_lab.cli import app

# Typer forces Rich terminal rendering under GITHUB_ACTIONS/FORCE_COLOR, and
# NO_COLOR alone does not strip Rich's bold/dim styles: escapes then split
# option names (e.g. "--dataset" arrives as separate styled "-"/"-dataset"
# segments). TERM=dumb stops Rich selecting a colour system, and _plain()
# strips any remaining escapes so assertions check text, not styling.
runner = CliRunner(env={"NO_COLOR": "1", "TERM": "dumb"})

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")


def _plain(text: str) -> str:
    return _ANSI_ESCAPE_RE.sub("", text)


def test_help_exits_zero_and_lists_every_command() -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    output = _plain(result.output)
    for command in (
        "data",
        "db",
        "train",
        "evaluate",
        "retrain",
        "promote",
        "serve",
        "rollback",
        "registry",
        "monitor",
        "simulate-traffic",
        "status",
        "events",
    ):
        assert command in output


def test_retrain_help_lists_the_workflow_options() -> None:
    result = runner.invoke(app, ["retrain", "--help"])

    assert result.exit_code == 0
    output = _plain(result.output)
    for option in (
        "--dataset",
        "--trigger",
        "--drift-report",
        "--actor",
        "--reason",
        "--run-name",
        "--tracking-uri",
        "--database-url",
    ):
        assert option in output


def test_serve_help_lists_host_and_port() -> None:
    result = runner.invoke(app, ["serve", "--help"])

    assert result.exit_code == 0
    output = _plain(result.output)
    assert "--host" in output
    assert "--port" in output


def test_rollback_requires_a_reason() -> None:
    result = runner.invoke(app, ["rollback", "--to-version", "1", "--reason", " "])

    assert result.exit_code == 2
    assert "--reason must not be empty" in _plain(result.stderr)


def test_rollback_requires_a_target_version() -> None:
    result = runner.invoke(app, ["rollback", "--reason", "because"])

    assert result.exit_code == 2
    assert "--to-version" in _plain(result.stderr)


def test_rollback_rejects_an_empty_target_version() -> None:
    result = runner.invoke(app, ["rollback", "--to-version", " ", "--reason", "because"])

    assert result.exit_code == 2
    assert "--to-version must not be empty" in _plain(result.stderr)


def test_registry_requires_a_subcommand() -> None:
    result = runner.invoke(app, ["registry"])

    assert result.exit_code != 0
    assert "reconcile" in _plain(result.output)

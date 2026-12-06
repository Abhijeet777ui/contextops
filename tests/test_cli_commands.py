import json

from click.testing import CliRunner
from contextops import __version__
from contextops.cli.main import cli


def test_badge_command_green():
    runner = CliRunner()
    result = runner.invoke(cli, ["badge", "--score", "92"])
    assert result.exit_code == 0
    assert "https://img.shields.io/badge/ContextOps-92-green" in result.output
    assert "[![ContextOps]" in result.output


def test_badge_command_yellow():
    runner = CliRunner()
    result = runner.invoke(cli, ["badge", "--score", "75"])
    assert result.exit_code == 0
    assert "ContextOps-75-yellow" in result.output


def test_badge_command_red():
    runner = CliRunner()
    result = runner.invoke(cli, ["badge", "--score", "50"])
    assert result.exit_code == 0
    assert "ContextOps-50-red" in result.output


def test_telemetry_status_command():
    runner = CliRunner()
    result = runner.invoke(cli, ["telemetry", "status"])
    assert result.exit_code == 0
    assert "Telemetry is" in result.output
    assert "File path:" in result.output


def test_telemetry_log_command():
    runner = CliRunner()
    result = runner.invoke(cli, ["telemetry", "log"])
    assert result.exit_code == 0


def test_version_matches_package():
    runner = CliRunner()
    result = runner.invoke(cli, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_inspect_does_not_label_active_density_as_shadow(tmp_path):
    context_file = tmp_path / "context.json"
    context_file.write_text(
        json.dumps({"system": "Answer with the supplied evidence."}),
        encoding="utf-8",
    )
    runner = CliRunner()
    result = runner.invoke(cli, ["inspect", str(context_file)])

    assert result.exit_code == 0
    assert "does not affect the score" not in result.output
    assert "Shadow Metrics" not in result.output

import json
import re

import pandas as pd
import pytest
from typer.testing import CliRunner

from dataset_audit import Config, ConfigError, load_config, run_audit
from dataset_audit.cli import app
from dataset_audit.load import read_table
from dataset_audit.report import to_html

runner = CliRunner()


@pytest.fixture
def files(tmp_path, clean):
    clean["leak"] = clean["churned"]
    clean.head(300).to_csv(tmp_path / "train.csv", index=False)
    clean.tail(200).to_csv(tmp_path / "test.csv", index=False)
    return tmp_path


def run(*args):
    return runner.invoke(app, ["run", *map(str, args)])


def test_run_writes_every_output(files):
    result = run(
        files / "train.csv",
        "--target",
        "churned",
        "--test",
        files / "test.csv",
        "--html",
        files / "out.html",
        "--json",
        files / "out.json",
    )
    assert result.exit_code == 0, result.output
    assert "Findings: 1 high" in result.output
    data = json.loads((files / "out.json").read_text(encoding="utf-8"))
    assert data["findings"][0]["columns"] == ["leak"]
    assert "predicts churned" in (files / "out.html").read_text(encoding="utf-8")


def test_fail_on_sets_the_exit_code(files):
    args = (files / "train.csv", "-t", "churned", "--quiet")
    assert run(*args, "--fail-on", "high").exit_code == 1
    assert run(*args, "--fail-on", "high", "--ignore", "leak").exit_code == 0
    assert run(*args).output == ""


def test_config_file_and_override(files):
    config = files / "audit.toml"
    config.write_text(
        'target = "churned"\nfail_on = "high"\n[thresholds]\nmissing_high = 0.4\n', encoding="utf-8"
    )
    assert load_config(config).thresholds.missing_high == 0.4
    assert run(files / "train.csv", "-c", config).exit_code == 1
    assert run(files / "train.csv", "-c", config, "--fail-on", "none").exit_code == 0


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("tarqet = 'x'", "unknown setting: tarqet"),
        ("[thresholds]\npsi = 1", "unknown threshold: psi"),
        ("[thresholds]\npsi_high = 'big'", "must be a number"),
        ("thresholds = 3", "must be a table"),
        ("disable = 'drift'", "must be a list"),
        ("disable = ['magic']", "isn't one of"),
        ("target = 3", "must be text"),
        ("task = 'guess'", "isn't one of"),
        ("= nonsense", "isn't valid TOML"),
    ],
)
def test_bad_config(tmp_path, text, message):
    path = tmp_path / "bad.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        load_config(path)


def test_init_config_round_trips(tmp_path):
    path = tmp_path / "new.toml"
    assert runner.invoke(app, ["init-config", str(path)]).exit_code == 0
    assert load_config(path) == Config()
    assert runner.invoke(app, ["init-config", str(path)]).exit_code == 2


def test_errors_exit_with_2(files):
    assert run(files / "nope.csv").exit_code == 2
    assert run(files / "train.csv", "-t", "nope").exit_code == 2
    assert run(files / "train.csv", "-c", files / "nope.toml").exit_code == 2
    assert run(files / "train.csv", "--html", files / "no" / "dir.html").exit_code == 2
    (files / "notes.docx").write_text("x")
    assert run(files / "notes.docx").exit_code == 2
    (files / "empty.csv").write_text("")
    assert run(files / "empty.csv").exit_code == 2


def test_tsv_and_spaces_after_commas(tmp_path):
    (tmp_path / "a.tsv").write_text("x\ty\n1\tq\n", encoding="utf-8")
    assert read_table(tmp_path / "a.tsv")["y"].tolist() == ["q"]
    (tmp_path / "a.csv").write_text("x, y\n1, q\n", encoding="utf-8")
    assert read_table(tmp_path / "a.csv")["y"].tolist() == ["q"]


def test_html_escapes_names_and_values():
    evil = "<script>alert(1)</script>"
    df = pd.DataFrame({evil: ["a"] * 60, "y": [evil, "ok"] * 30})
    page = to_html(run_audit(df, Config(target="y"), name=evil), note=evil)
    assert "<script" not in page
    assert "&lt;script&gt;" in page


def test_html_is_self_contained(clean):
    page = to_html(run_audit(clean, Config(target="churned"), clean.sample(100, random_state=0)))
    assert not re.search(r"<(script|link|img)|url\(|@import", page)
    assert "Shift between" in page


def test_markup_in_names_is_printed_as_is(tmp_path):
    path = tmp_path / "m.csv"
    pd.DataFrame({"[red]x[/red]": [1] * 5}).to_csv(path, index=False)
    assert "[red]x[/red]" in run(path).output


def test_clean_file_says_so(tmp_path):
    path = tmp_path / "ok.csv"
    pd.DataFrame({"x": [1, 2, 3, 4, 5]}).to_csv(path, index=False)
    result = run(path)
    assert "No problems found" in result.output
    assert "Not checked: class balance, target leakage, train/test shift." in result.output

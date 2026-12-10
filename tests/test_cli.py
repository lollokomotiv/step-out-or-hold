import pandas as pd
import pytest

from step_out_or_hold.__main__ import main


def test_help_lists_the_two_commands(capsys):
    with pytest.raises(SystemExit) as exit_:
        main(["--help"])
    assert exit_.value.code == 0
    out = capsys.readouterr().out
    assert "run" in out and "robustness" in out


def test_unknown_command_is_an_error():
    with pytest.raises(SystemExit) as exit_:
        main(["estimate"])
    assert exit_.value.code != 0


@pytest.mark.network
def test_run_writes_tables_and_figures(tmp_path):
    main(["run", "--out", str(tmp_path), "--n-boot", "20"])
    for name in ["effects.csv", "summary.csv", "effects.png", "who_could_step_out.png"]:
        assert (tmp_path / name).stat().st_size > 0
    effects = pd.read_csv(tmp_path / "effects.csv")
    assert {"outcome", "group", "estimate", "ci_low", "ci_high"} <= set(effects.columns)
    summary = pd.read_csv(tmp_path / "summary.csv")
    metres = summary.set_index("outcome").loc["metres"]
    assert metres.n + metres.outside_overlap == 5363   # the comparison table of the open data


@pytest.mark.network
def test_robustness_writes_every_variant(tmp_path):
    main(["robustness", "--out", str(tmp_path), "--n-boot", "20"])
    table = pd.read_csv(tmp_path / "robustness.csv")
    assert table.variant.nunique() >= 7

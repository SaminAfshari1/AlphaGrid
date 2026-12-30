import json

from alphagrid.experiment import run_experiment


def test_end_to_end_run_writes_test_artifacts(tmp_path):
    a = run_experiment(tmp_path / "one", seed=3, periods=150,
                       population=6, generations=2)
    b = run_experiment(tmp_path / "two", seed=3, periods=150,
                       population=6, generations=2)
    assert a == b
    assert a["synthetic"]
    assert (tmp_path / "one" / "selected_policy.npz").exists()
    assert (tmp_path / "one" / "test_equity.csv").exists()
    assert (tmp_path / "one" / "test_equity.png").exists()
    assert json.loads((tmp_path / "one" / "summary.json").read_text()) == a

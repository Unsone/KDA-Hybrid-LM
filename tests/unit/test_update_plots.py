import csv
import json

import numpy as np
import pytest
from matplotlib.figure import Figure

from kda_hybrid_lm.train.plot import read_traces, plot_results


def test_old_trace_reconstructs_update_rms_and_plots(tmp_path, monkeypatch):
    # Deliberately shuffled columns: do not assume 'step' occupies column zero.
    header = ["parameter", "numel", "step", "norm", "norm_ratio", "relative_update",
              "update_norm", "adam_direction_rms", "effective_lr", "has_grad"]
    with (tmp_path / "weights.csv").open("w", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(header)
        writer.writerow(["weight", 4, 0, 2, 1, "nan", "nan", "nan", 0.1, 0])
        writer.writerow(["weight", 4, 1, 1.8, 0.9, 0.1, 0.2, 1, 0.1, 1])
        writer.writerow(["weight", 4, 2, 1.8, 0.9, 0, 0, "nan", 0.1, 0])
    keys, rows = read_traces(tmp_path / "weights.csv")
    values = rows["weight"]
    assert values[1, keys.index("update_rms") + 1] == pytest.approx(0.1)
    assert values[1, keys.index("adam_step_rms") + 1] == pytest.approx(0.1)
    assert values[2, keys.index("adam_step_rms") + 1] == 0
    assert np.isnan(values[0, keys.index("adam_step_rms") + 1])
    (tmp_path / "metrics.jsonl").write_text(json.dumps(
        dict(tokens=8, train_loss=2, validation=dict(nll=2.1))) + "\n")
    scaled = tmp_path / "scaled"
    scaled.mkdir()
    (scaled / "metrics.jsonl").write_text((tmp_path / "metrics.jsonl").read_text())
    (scaled / "weights.csv").write_text(
        (tmp_path / "weights.csv").read_text().replace("0.1,0.2,1,0.1,1", "3,6,1,3,1"))
    limits = []
    original_save = Figure.savefig

    def capture_limits(figure, path, *args, **kwargs):
        if str(path).endswith("_updates.png"):
            limits.append(figure.axes[0].get_ylim())
        return original_save(figure, path, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture_limits)
    output = tmp_path / "figures"
    plot_results([dict(path=str(tmp_path), optimizer="adam", seed=42),
                  dict(path=str(scaled), optimizer="adam_s", seed=42)], output, ("updates",))
    assert (output / "weight_updates.png").stat().st_size > 1000
    assert not (output / "weight.png").exists()
    assert limits[0][1] >= 6  # A larger later curve must not be clipped by the first run.


def test_minimal_legacy_trace_remains_readable(tmp_path):
    path = tmp_path / "old.csv"
    path.write_text("step,parameter,norm,norm_ratio,relative_update\n0,w,2,1,nan\n")
    keys, values = read_traces(path)
    assert keys == ("norm", "norm_ratio", "relative_update")
    assert values["w"].shape == (1, 4)

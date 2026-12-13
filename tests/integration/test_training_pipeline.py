import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from kda_hybrid_lm.models import HybridLM, ModelConfig
from kda_hybrid_lm.train.trainer import run_training, seed_all
from kda_hybrid_lm.train.plot import load_results

ROOT = Path(__file__).resolve().parents[2]


def test_reproducible_training_and_checkpoint(tmp_path):
    config = ModelConfig(vocab_size=8, hidden_dim=8, intermediate_dim=16,
                         num_heads=2, layer_types=("gdn", "softmax"), dropout=0.2)
    data = np.tile(np.arange(8, dtype=np.uint16), 20)
    seed_all(13)
    initial = HybridLM(config).state_dict()
    checkpoints = []
    logs = []
    for repeat in range(2):
        path = tmp_path / str(repeat)
        result = run_training(
            config, data, data, path, lr=0.01, seed=13,
            steps=2, batch_size=2, accumulation=2, length=4,
            eval_every=2, eval_batches=2, device="cpu",
        )
        assert result["tokens"] == 32
        rows = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
        assert rows[-1]["validation"]["tokens"] == 16
        logs.append(rows)
        checkpoints.append(torch.load(path / "last.pt", weights_only=True))
    assert logs[0] == logs[1]
    first, second = checkpoints
    for name in first["model"]:
        torch.testing.assert_close(first["model"][name], second["model"][name], rtol=0, atol=0)
    assert first["optimizer"]["state"]
    assert any(not torch.equal(initial[name], first["model"][name]) for name in initial)
    restored = HybridLM(ModelConfig(**first["config"]))
    restored.load_state_dict(first["model"])
    tokens = torch.arange(4).view(1, 4)
    restored.eval()
    assert torch.isfinite(restored(tokens).logits).all()


def test_cli_hybrid_layout_and_relocated_plot(tmp_path):
    output = tmp_path / "run"
    subprocess.run([
        sys.executable, str(ROOT / "scripts/train_lm.py"),
        "--mode", "smoke", "--device", "cpu", "--steps", "2",
        "--length", "4", "--layer-types", "gdn", "gdn", "gdn", "softmax",
        "--seeds", "42", "--output", str(output),
    ], check=True, cwd=ROOT, capture_output=True, text=True)
    config = json.loads((output / "seed42/config.json").read_text())
    assert config["model"]["layer_types"] == ["gdn", "gdn", "gdn", "softmax"]
    summary = json.loads((output / "summary.json").read_text())
    assert summary[0]["test"]["tokens"] > 0
    assert (output / "figures/loss.png").is_file()
    relocated = tmp_path / "downloaded"
    output.rename(relocated)
    results = load_results([relocated])
    assert Path(results[0]["path"]) == relocated / "seed42"
    subprocess.run([
        sys.executable, str(ROOT / "scripts/plot_training.py"),
        "--runs", str(relocated),
    ], check=True, cwd=ROOT, capture_output=True, text=True)

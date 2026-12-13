import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_results(roots):
    """按结果目录查找日志，支持把服务器结果下载到本机后重绘。"""
    results = []
    for root in map(Path, roots):
        summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
        for row in summary:
            results.append({**row, "path": str(root / f"seed{row['seed']}")})
    return results


def plot_results(results, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for run in results:
        path = Path(run["path"])
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        layout = "/".join(config["model"]["layer_types"])
        label = f"{layout} seed={run['seed']} lr={run['lr']:g}"
        rows = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
        train = [row for row in rows if "train_loss" in row]
        valid = [row for row in rows if "validation" in row]
        axes[0].plot([row["tokens"] for row in train],
                     [row["train_loss"] for row in train], label=label)
        axes[1].plot([row["tokens"] for row in valid],
                     [row["validation"]["nll"] for row in valid], label=label)
    for axis, title in zip(axes, ["Training loss", "Validation NLL"]):
        axis.set(xlabel="Target tokens", ylabel=title)
        axis.grid(alpha=0.2)
        axis.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "loss.png", dpi=130)
    plt.close(fig)

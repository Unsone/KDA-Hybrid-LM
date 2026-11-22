import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


WEIGHT_KEYS = ("norm", "norm_ratio", "relative_update")
OPTIMIZER_KEYS = ("grad_rms", "momentum_rms", "momentum_hat_rms",
                  "sqrt_second_moment_hat_rms", "adam_direction_rms")
UPDATE_KEYS = ("update_norm", "update_rms", "adam_step_rms", "relative_update")
UPDATE_LABELS = ("Actual update L2", "Actual update RMS",
                 "LR * Adam direction RMS", "Update L2 / pre-weight L2")


def load_results(roots, optimizers):
    """按下载后的目录定位日志，不依赖 summary 中服务器的绝对路径。"""
    results = []
    seen = set()
    for root in map(Path, roots):
        for row in json.loads((root / "summary.json").read_text(encoding="utf-8")):
            if row["optimizer"] not in optimizers:
                continue
            identity = (row["optimizer"], row["seed"])
            if identity in seen:
                raise ValueError(f"Duplicate run {identity}; choose one result directory per run")
            seen.add(identity)
            # 同时支持 compare 的 repeat 子目录和单次 train 模式。
            folder = root / "repeat" / f"{row['optimizer']}-seed{row['seed']}"
            if not folder.is_dir():
                folder = root / "train"
            if not (folder / "metrics.jsonl").is_file() or not (folder / "weights.csv").is_file():
                raise FileNotFoundError(f"Missing downloaded logs for {identity} under {root}")
            results.append({**row, "path": str(folder)})
    missing = set(optimizers) - {r["optimizer"] for r in results}
    if missing:
        raise ValueError(f"No results for optimizers: {sorted(missing)}")
    return results


def read_traces(path):
    # 只保留画图需要的数值列，避免 6 份大 CSV 常驻数百万个字符串字典。
    by_name = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.reader(source)
        header = next(reader)
        keys = WEIGHT_KEYS + (OPTIMIZER_KEYS if all(k in header for k in OPTIMIZER_KEYS) else ())
        extra_keys = [k for k in ("update_norm", "update_rms", "adam_step_rms",
                                  "weight_update_cosine") if k in header]
        derived = {}
        if "update_rms" not in header and {"update_norm", "numel"} <= set(header):
            extra_keys.append("update_rms")
            derived["update_rms"] = (header.index("update_norm"), header.index("numel"))
        if "adam_step_rms" not in header and {"adam_direction_rms", "effective_lr"} <= set(header):
            extra_keys.append("adam_step_rms")
            derived["adam_step_rms"] = (header.index("adam_direction_rms"), header.index("effective_lr"))
        keys += tuple(extra_keys)
        indices = [(k, header.index(k) if k not in derived else None) for k in ("step", *keys)]
        name_index = header.index("parameter")
        step_index = header.index("step")
        has_grad_index = header.index("has_grad") if "has_grad" in header else None
        for row in reader:
            values = []
            for key, index in indices:
                if index is not None:
                    value = float(row[index])
                else:
                    a, b = (float(row[i]) for i in derived[key])
                    value = a / np.sqrt(b) if key == "update_rms" else a * b
                    # No gradient means no Adam step, not an undefined step.
                    if key == "adam_step_rms" and has_grad_index is not None:
                        if float(row[step_index]) > 0 and row[has_grad_index] == "0":
                            value = 0.0
                values.append(value)
            by_name[row[name_index]].append(values)
    return keys, {name: np.asarray(rows) for name, rows in by_name.items()}


def plot_results(results, output, plot_kinds=("weights", "optimizer", "updates")):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    colors = {"adam": "tab:blue", "adam_s": "tab:orange", "shuffled": "tab:green",
              "adam_s_theory": "tab:purple", "adam_s_matrix": "tab:cyan",
              "adam_norm": "tab:red"}
    traces = defaultdict(list)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for run in results:
        label = f"{run['optimizer']} seed={run['seed']}"
        color = colors[run["optimizer"]]
        path = Path(run["path"])
        rows = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
        train = [r for r in rows if "train_loss" in r]
        valid = [r for r in rows if "validation" in r]
        axes[0].plot([r["tokens"] for r in train], [r["train_loss"] for r in train],
                     label=label, color=color, alpha=0.7)
        axes[1].plot([r["tokens"] for r in valid], [r["validation"]["nll"] for r in valid],
                     label=label, color=color, alpha=0.7)
        keys, by_name = read_traces(path / "weights.csv")
        for name, entries in by_name.items():
            traces[name].append((label, color, keys, entries))
    for axis, title in zip(axes, ["Training loss", "Validation NLL"]):
        axis.set(xlabel="Target tokens", ylabel=title)
        axis.grid(alpha=0.2)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "loss.png", dpi=130)
    plt.close(fig)
    for name, runs in traces.items():
        specs = {
            "weights": (WEIGHT_KEYS, WEIGHT_KEYS, "", 8),
            "optimizer": (OPTIMIZER_KEYS, OPTIMIZER_KEYS, "_optimizer", 11),
            "updates": (UPDATE_KEYS, UPDATE_LABELS, "_updates", 10),
        }
        for kind in plot_kinds:
            plot_keys, labels, suffix, height = specs[kind]
            selected = [run for run in runs if all(k in run[2] for k in plot_keys)]
            if not selected:
                continue
            fig, axes = plt.subplots(len(plot_keys), 1, figsize=(10, height), sharex=True)
            for label, color, keys, entries in selected:
                steps = entries[:, 0]
                for axis, key, ylabel in zip(axes, plot_keys, labels):
                    axis.plot(steps, entries[:, 1 + keys.index(key)],
                              label=label, color=color, alpha=0.7)
                    axis.set_ylabel(ylabel, fontsize=8)
                    axis.grid(alpha=0.2)
            if kind == "updates":
                # Set limits only after every optimizer has contributed to autoscaling.
                for axis in axes:
                    axis.set_ylim(bottom=0)
            axes[0].set_title(name)
            axes[0].legend(fontsize=7)
            axes[-1].set_xlabel("Optimizer step")
            fig.tight_layout()
            fig.savefig(output / f"{name}{suffix}.png", dpi=120)
            plt.close(fig)
    print(f"Figures: {output}", flush=True)

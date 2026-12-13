"""重绘语言模型训练曲线，可同时传入多个架构的结果目录。"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kda_hybrid_lm.train.plot import load_results, plot_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = load_results(args.runs)
    plot_results(results, args.output or args.runs[0] / "figures")


if __name__ == "__main__":
    main()

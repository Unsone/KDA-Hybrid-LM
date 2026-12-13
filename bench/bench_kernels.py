"""Compare complete Mixer forwards, including projections and layout copies."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from kda_hybrid_lm.mixers import DeltaNet, GatedDeltaNet, KDA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mixer", choices=["delta", "gdn", "kda"], default="kda")
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    from triton.testing import do_bench
    import triton

    torch.manual_seed(42)
    dtype = getattr(torch, args.dtype)
    hidden = args.head_dim * args.heads
    mixer_class = {"delta": DeltaNet, "gdn": GatedDeltaNet, "kda": KDA}[args.mixer]
    model = mixer_class(hidden, args.heads).to(device="cuda", dtype=dtype).eval()
    x = torch.randn(args.batch_size, args.length, hidden, device="cuda", dtype=dtype)
    times = {}
    with torch.inference_mode():
        reference, reference_state = model(x, use_cache=True)
        for backend in ("torch", "triton"):
            model.backend = backend
            output, state = model(x, use_cache=True)
            tolerance = 3e-4 if dtype == torch.float32 else 3e-2
            torch.testing.assert_close(output, reference, atol=tolerance, rtol=tolerance)
            torch.testing.assert_close(state, reference_state, atol=3e-4, rtol=3e-4)
            # do_bench warms up and uses GPU timing; compilation is excluded.
            times[backend] = do_bench(lambda: model(x, use_cache=True))
    result = dict(mixer=args.mixer, length=args.length, head_dim=args.head_dim,
                  heads=args.heads, batch_size=args.batch_size, dtype=args.dtype,
                  gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  triton=triton.__version__, milliseconds=times,
                  speedup=times["torch"] / times["triton"],
                  scope="complete Mixer forward, not training or isolated recurrence")
    text = json.dumps(result, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

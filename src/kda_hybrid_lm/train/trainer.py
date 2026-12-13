import hashlib
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from kda_hybrid_lm.models import HybridLM
from .optim import build_optimizer


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def batch_at(data, batch_size, length, generator, device):
    starts = torch.randint(len(data) - length, (batch_size,), generator=generator).tolist()
    chunks = []
    for start in starts:
        chunks.append(data[start:start + length + 1])
    chunks = np.stack(chunks).astype(np.int64)
    batch = torch.from_numpy(chunks).to(device)
    return batch[:, :-1], batch[:, 1:]


@torch.inference_mode()
def evaluate(model, data, length, batch_size, max_batches):
    """固定、不重叠的目标 token，按有效 token 数加权。"""
    model.eval()
    total_loss = 0
    total_tokens = 0
    device = next(model.parameters()).device
    blocks = min((len(data) - 1) // length, batch_size * max_batches)
    if blocks == 0:
        raise ValueError("Validation data is shorter than one sequence")
    for start in range(0, blocks, batch_size):
        rows = []
        end = min(start + batch_size, blocks)
        for index in range(start, end):
            token_start = index * length
            row = np.asarray(data[token_start:token_start + length + 1])
            rows.append(row)
        batch = torch.from_numpy(np.stack(rows).astype(np.int64)).to(device)
        output = model(batch[:, :-1], labels=batch[:, 1:], shift_labels=False)
        count = batch.size(0) * length
        total_loss += output.loss.item() * count
        total_tokens += count
    model.train()
    nll = total_loss / total_tokens
    if not math.isfinite(nll):
        raise FloatingPointError("Nonfinite validation loss")
    return {"nll": nll, "ppl": math.exp(min(nll, 700)), "tokens": total_tokens}


def _parameter_digest(model):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode())
        values = parameter.detach().cpu().numpy().tobytes()
        digest.update(values)
    return digest


def _accumulate_gradients(model, train, batch_size, length, rng, device, accumulation, step):
    loss_sum = 0.0
    for _ in range(accumulation):
        inputs, targets = batch_at(train, batch_size, length, rng, device)
        output = model(inputs, labels=targets, shift_labels=False)
        loss = output.loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        scaled_loss = loss / accumulation
        scaled_loss.backward()
        loss_sum += loss.detach().item()
    return loss_sum


def _save_checkpoint(model, optimizer, config, metadata, steps, rng, path):
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": asdict(config),
        "metadata": metadata,
        "step": steps,
        "torch_rng": torch.get_rng_state(),
        "data_rng": rng.get_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    torch.save(checkpoint, path)


def run_training(config, train, valid, output_dir, *, lr, seed,
                 steps, batch_size, accumulation, length, eval_every, eval_batches,
                 device):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    seed_all(seed)
    model = HybridLM(config).to(device)
    digest = _parameter_digest(model)
    optimizer = build_optimizer(model, lr)
    rng = torch.Generator().manual_seed(seed + 100000)
    metadata = dict(model=asdict(config), optimizer="adam", lr=lr, seed=seed,
                    steps=steps, batch_size=batch_size,
                    accumulation=accumulation, length=length, device=str(device),
                    initial_sha256=digest.hexdigest(),
                    torch_version=str(torch.__version__), precision="float32",
                    weight_decay=0,
                    data_order_seed=seed + 100000)
    (output_dir / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    start_time = time.perf_counter()
    tokens = 0
    with (output_dir / "metrics.jsonl").open("w", encoding="utf-8") as log:
        baseline = evaluate(model, valid, length, batch_size, eval_batches)
        log.write(json.dumps({"step": 0, "tokens": 0, "validation": baseline}) + "\n")
        for step in range(1, steps + 1):
            optimizer.zero_grad(set_to_none=True)
            loss_sum = _accumulate_gradients(
                model, train, batch_size, length, rng, device, accumulation, step,
            )
            optimizer.step()
            tokens += batch_size * length * accumulation
            row = {"step": step, "tokens": tokens, "train_loss": loss_sum / accumulation}
            if step % eval_every == 0 or step == steps:
                metrics = evaluate(model, valid, length, batch_size, eval_batches)
                row["validation"] = metrics
                print(f"adam seed={seed} lr={lr:g} step={step}/{steps} "
                      f"loss={row['train_loss']:.4f} val={metrics['nll']:.4f}", flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
        elapsed = time.perf_counter() - start_time
        result = dict(optimizer="adam", lr=lr, seed=seed,
                      tokens=tokens, seconds=elapsed, tokens_per_second=tokens / elapsed,
                      validation=metrics, initial_sha256=digest.hexdigest(), path=str(output_dir))
        _save_checkpoint(
            model, optimizer, config, metadata, steps, rng, output_dir / "last.pt",
        )
        (output_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result

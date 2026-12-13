"""Shared inference-only recurrence: rows=value, columns=key."""
import torch
import triton
import triton.language as tl


@triton.jit
def _recurrent_kernel(
    Q, K, V, Beta, Alpha, Initial, Output, Final,
    LENGTH: tl.constexpr, DIM: tl.constexpr, CHANNEL_GATE: tl.constexpr,
    HAS_GATE: tl.constexpr, KEY_BLOCK: tl.constexpr, VALUE_BLOCK: tl.constexpr,
):
    head = tl.program_id(0)  # Flattened batch/head index.
    rows = tl.program_id(1) * VALUE_BLOCK + tl.arange(0, VALUE_BLOCK)
    cols = tl.arange(0, KEY_BLOCK)
    state_offsets = head * DIM * DIM + rows[:, None] * DIM + cols[None, :]
    state_mask = (rows[:, None] < DIM) & (cols[None, :] < DIM)
    memory = tl.load(Initial + state_offsets, state_mask, other=0).to(tl.float32)

    for t in range(LENGTH):
        token = head * LENGTH + t
        query = tl.load(Q + token * DIM + cols, cols < DIM, other=0).to(tl.float32)
        key = tl.load(K + token * DIM + cols, cols < DIM, other=0).to(tl.float32)
        value = tl.load(V + token * DIM + rows, rows < DIM, other=0).to(tl.float32)
        beta = tl.load(Beta + token).to(tl.float32)
        if HAS_GATE:
            if CHANNEL_GATE:
                alpha = tl.load(Alpha + token * DIM + cols, cols < DIM, other=0).to(tl.float32)
                memory = memory * alpha[None, :]
            else:
                alpha = tl.load(Alpha + token).to(tl.float32)
                memory = memory * alpha
        prediction = tl.sum(memory * key[None, :], axis=1)
        correction = beta * (value - prediction)
        memory = memory + correction[:, None] * key[None, :]
        result = tl.sum(memory * query[None, :], axis=1)
        tl.store(Output + token * DIM + rows, result, rows < DIM)

    tl.store(Final + state_offsets, memory, state_mask)


def recurrent_forward(q, k, v, beta, alpha=None, state=None):
    """Inputs [B,H,T,D], beta [B,H,T,1], alpha scalar/channel gates.

    Q/K normalization and sigmoid gates belong to the caller. Returns FP32
    output [B,H,T,D] and final state [B,H,D,D]. No input is modified.
    This forward kernel deliberately rejects autograd instead of losing gradients.
    """
    tensors = [q, k, v, beta, alpha, state]
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in tensors):
        raise RuntimeError("Triton recurrence is inference-only; use torch backend for training")
    if not q.is_cuda:
        raise ValueError("Triton recurrence requires CUDA tensors")
    batch, heads, length, dim = q.shape
    q, k, v, beta = [t.contiguous() for t in (q, k, v, beta)]
    if state is None:
        state = torch.zeros(batch, heads, dim, dim, device=q.device, dtype=torch.float32)
    state = state.float().contiguous()
    output = torch.empty(q.shape, device=q.device, dtype=torch.float32)
    final = torch.empty_like(state)
    has_gate = alpha is not None
    channel_gate = has_gate and alpha.shape[-1] != 1
    alpha = alpha.contiguous() if has_gate else beta
    grid = (batch * heads, triton.cdiv(dim, 16))
    with torch.cuda.device(q.device):
        _recurrent_kernel[grid](
            q, k, v, beta, alpha, state, output, final,
            length, dim, channel_gate, has_gate,
            triton.next_power_of_2(dim), 16, enable_fp_fusion=False,
        )
    return output, final

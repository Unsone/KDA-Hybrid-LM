def gated_delta_net(q, k, v, beta, alpha, state=None):
    """Triton FP32-state recurrent forward; inference only, optional initial state."""
    from ._recurrent import recurrent_forward
    return recurrent_forward(q, k, v, beta, alpha, state)

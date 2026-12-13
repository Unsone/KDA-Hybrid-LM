import pytest
import torch

from kda_hybrid_lm.models import HybridLM, ModelConfig
from kda_hybrid_lm.train.optim import build_optimizer


@pytest.mark.parametrize("layer_types", [
    ("softmax", "softmax"), ("gdn", "gdn"),
    ("gdn", "softmax"), ("kda", "softmax"),
])
def test_language_model_can_learn(layer_types):
    torch.manual_seed(23)
    model = HybridLM(ModelConfig(
        vocab_size=8, hidden_dim=16, intermediate_dim=40,
        num_heads=4, layer_types=layer_types,
    ))
    tokens = torch.arange(8).repeat(2, 2)
    optimizer = build_optimizer(model, lr=0.01)
    before = model(tokens, labels=tokens).loss.item()
    for _ in range(12):
        optimizer.zero_grad(set_to_none=True)
        loss = model(tokens, labels=tokens).loss
        loss.backward()
        optimizer.step()
    after = model(tokens, labels=tokens).loss.item()
    assert after < before
    assert all(torch.isfinite(p).all() for p in model.parameters())

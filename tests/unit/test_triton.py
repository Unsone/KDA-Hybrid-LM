import importlib.util

import pytest
import torch

from kda_hybrid_lm.mixers import DeltaNet, GatedDeltaNet, KDA


CLASSES = (DeltaNet, GatedDeltaNet, KDA)
GPU_AVAILABLE = torch.cuda.is_available() and importlib.util.find_spec("triton") is not None


def test_optional_kernel_import():
    from kda_hybrid_lm.kernels.triton import delta_net, gated_delta_net, kda
    assert all(callable(fn) for fn in (delta_net, gated_delta_net, kda))


@pytest.mark.skipif(not GPU_AVAILABLE, reason="Needs CUDA GPU and Triton")
@pytest.mark.parametrize("mixer_class", CLASSES)
@pytest.mark.parametrize("dim,length", [(6, 1), (16, 7), (40, 19)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_triton_matches_torch_and_streaming(mixer_class, dim, length, dtype):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("Device does not support BF16")
    torch.manual_seed(41)
    mixer = mixer_class(dim * 2, 2).to(device="cuda", dtype=dtype).eval()
    x = torch.randn(2, length, dim * 2, device="cuda", dtype=dtype)
    initial = torch.randn(2, 2, dim, dim, device="cuda") * 0.1
    saved = initial.clone()
    tolerance = 3e-4 if dtype == torch.float32 else 3e-2
    with torch.inference_mode():
        expected, expected_state = mixer(x, initial, use_cache=True)
        expected_zero, _ = mixer(x)
        mixer.backend = "triton"
        actual, state = mixer(x, initial, use_cache=True)
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
        torch.testing.assert_close(state, expected_state, atol=3e-4, rtol=3e-4)
        zero, no_cache = mixer(x)
        torch.testing.assert_close(zero, expected_zero, atol=tolerance, rtol=tolerance)
        assert no_cache is None
        pieces = []
        streamed_state = initial
        for start in range(0, length, 3):
            part, streamed_state = mixer(x[:, start:start + 3], streamed_state, True)
            pieces.append(part)
        torch.testing.assert_close(torch.cat(pieces, dim=1), actual, atol=tolerance, rtol=tolerance)
        torch.testing.assert_close(streamed_state, state, atol=3e-4, rtol=3e-4)
        torch.testing.assert_close(initial, saved, atol=0, rtol=0)


@pytest.mark.skipif(not GPU_AVAILABLE, reason="Needs CUDA GPU and Triton")
def test_triton_rejects_training():
    model = KDA(16, 2).cuda()
    model.backend = "triton"
    with pytest.raises(RuntimeError, match="inference-only"):
        model(torch.randn(1, 3, 16, device="cuda"))

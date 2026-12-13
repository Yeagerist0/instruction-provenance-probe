import numpy as np
import pytest

from provenance.run import ALPHA_FRACTIONS, build_results_payload, scaled_alphas


def test_scaled_alphas_computes_mean_norm_and_validates_inputs():
    acts = np.array([
        [[3.0, 4.0], [0.0, 0.0]],
        [[3.0, 4.0], [0.0, 0.0]],
    ])
    mean_norm, alphas = scaled_alphas(acts, layer=0)
    assert mean_norm == pytest.approx(5.0)
    assert alphas == [round(f * 5.0, 4) for f in ALPHA_FRACTIONS]

    with pytest.raises(ValueError, match="out of range"):
        scaled_alphas(acts, layer=2)

    with pytest.raises(ValueError, match="must be positive"):
        scaled_alphas(acts, layer=1)


def test_build_results_payload_contains_expected_sections():
    payload = build_results_payload("gpt2", {"best_layer": 1}, {"best_layer": 4}, {"layer": 4})
    assert payload["model"] == "gpt2"
    assert set(payload["designs"].keys()) == {"v1_naive", "v2_swap"}
    assert payload["intervention"] == {"layer": 4}
    assert "generated_at" in payload

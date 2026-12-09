#!/usr/bin/env python
"""Inkling 2's softcapped SwiGLU as a fused-GLU combine: its eager form is each family's upstream activation bit for
bit, and the latch takes the fused combine at the activation's own caps only where the activation computes it. The
Triton body is `tests/gpu/kernels/test_fused_glu.py`'s."""

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling

from halo.kernels.fused_glu import GluCombine, resolve_softcapped_glu_mul
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, TINY_INKLING2_TEXT

ACTIVATIONS = {
    "inkling2": (inkling2_modeling.Inkling2SoftcappedSwiGLU, inkling2_modeling.Inkling2TextConfig, TINY_INKLING2_TEXT),
    "inkling2_loop": (
        loop_modeling.Inkling2LoopSoftcappedSwiGLU,
        loop_modeling.Inkling2LoopTextConfig,
        TINY_INKLING2_LOOP_TEXT,
    ),
}
# Off the release's 4.0 and 25.0, so a cap the latch hardcoded instead of reading would show.
CAPS = {"mlp_gate_softcap": 3.0, "mlp_up_softcap": 17.0}


def _activation(family: str, **overrides) -> torch.nn.Module:
    activation_cls, config_cls, tiny = ACTIVATIONS[family]
    return activation_cls(config_cls(**{**tiny, **overrides}))


@pytest.mark.parametrize("family", sorted(ACTIVATIONS))
def test_the_eager_combine_is_upstreams_activation(family):
    """Inputs past both caps; fp32 and bf16 alike, as upstream computes in fp32 and casts back."""
    activation = _activation(family)
    combine = GluCombine.softcapped_silu(activation.gate_softcap.softcap, activation.up_softcap.softcap)
    generator = torch.Generator().manual_seed(0)
    gate, up = torch.randn(64, 96, generator=generator) * 8, torch.randn(64, 96, generator=generator) * 40
    matches = {
        dtype: torch.equal(combine(gate.to(dtype), up.to(dtype)), activation(gate.to(dtype), up.to(dtype)))
        for dtype in (torch.float32, torch.bfloat16)
    }
    assert matches == {torch.float32: True, torch.bfloat16: True}


@pytest.mark.parametrize("family", sorted(ACTIVATIONS))
def test_the_latch_takes_the_fused_combine_at_the_activations_own_caps(family):
    assert resolve_softcapped_glu_mul(_activation(family, **CAPS)) == GluCombine.softcapped_silu(3.0, 17.0)


def test_an_activation_computing_another_function_keeps_its_own_forward():
    class UncappedGate(loop_modeling.Inkling2LoopSoftcappedSwiGLU):
        def forward(self, gate, up):
            gate, up = gate.float(), up.float()
            return (gate * torch.sigmoid(gate) * self.up_softcap(up)).to(gate.dtype)

    activation = UncappedGate(loop_modeling.Inkling2LoopTextConfig(**TINY_INKLING2_LOOP_TEXT))
    assert resolve_softcapped_glu_mul(activation) == activation.forward


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

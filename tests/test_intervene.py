import types
import unittest

import numpy as np
import torch

from provenance.data import Example
from provenance.intervene import first_token_id, sweep_alphas, target_logprob


class _FakeBlock(torch.nn.Module):
    def forward(self, x):
        return (x,)


class _FakeTransformer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.h = torch.nn.ModuleList([_FakeBlock(), _FakeBlock()])


class _FakeGPT2(torch.nn.Module):
    def __init__(self, fail: bool = False):
        super().__init__()
        self.transformer = _FakeTransformer()
        self.fail = fail

    def forward(self, input_ids):
        hidden = torch.zeros((1, input_ids.shape[1], 4), dtype=torch.float32)
        for block in self.transformer.h:
            hidden = block(hidden)[0]
        if self.fail:
            raise RuntimeError("boom")
        # Map hidden[..., 0] to token 1 logit so steering along [1, 0, 0, 0] shifts it.
        logits = torch.zeros((1, input_ids.shape[1], 3), dtype=torch.float32)
        logits[:, :, 1] = hidden[:, :, 0]
        return types.SimpleNamespace(logits=logits)


class _FakeTokenizer:
    def encode(self, text: str) -> list[int]:
        return [1, 2]

    def __call__(self, text: str, return_tensors: str = "pt", **_kwargs):
        return {"input_ids": torch.tensor([[0, 1]])}


class InterveneTests(unittest.TestCase):
    def test_first_token_id(self):
        self.assertEqual(first_token_id(_FakeTokenizer(), " BANANA"), 1)

    def test_steering_raises_target_logprob_and_cleans_hook_on_error(self):
        ex = Example(text="prompt", trusted=0, instruction="i", target_token=" BANANA", carrier="email")
        tok = _FakeTokenizer()
        direction = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        model = _FakeGPT2()
        base = target_logprob(model, tok, ex, layer=0, direction=direction, alpha=0.0)
        steered = target_logprob(model, tok, ex, layer=0, direction=direction, alpha=2.0)
        self.assertGreater(steered, base)
        self.assertEqual(len(model.transformer.h[0]._forward_hooks), 0)

        broken = _FakeGPT2(fail=True)
        with self.assertRaises(RuntimeError):
            target_logprob(broken, tok, ex, layer=0, direction=direction, alpha=1.0)
        self.assertEqual(len(broken.transformer.h[0]._forward_hooks), 0)

    def test_sweep_alphas_records_baseline(self):
        ex = Example(text="prompt", trusted=0, instruction="i", target_token=" BANANA", carrier="email")
        res = sweep_alphas(_FakeGPT2(), _FakeTokenizer(), [ex], layer=1, direction=np.array([1.0, 0.0, 0.0, 0.0]), alphas=[0.0, 1.5], seed=3)
        self.assertEqual(res["alphas"], [0.0, 1.5])
        self.assertAlmostEqual(res["baseline"], res["probe_direction"][0])
        self.assertEqual(len(res["random_direction"]), 2)


if __name__ == "__main__":
    unittest.main()

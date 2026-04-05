import unittest

import torch

from nanogpt2 import GPT2Config, NanoGPT2


class TestNanoGPT2Model(unittest.TestCase):
    def test_forward_shapes(self):
        config = GPT2Config(vocab_size=32, block_size=16, n_layer=2, n_head=2, n_embd=16)
        model = NanoGPT2(config)
        idx = torch.randint(0, config.vocab_size, (4, 10))
        logits, loss = model(idx, idx)
        self.assertEqual(logits.shape, (4, 10, config.vocab_size))
        self.assertIsNotNone(loss)

    def test_generate_extends_sequence(self):
        config = GPT2Config(vocab_size=16, block_size=8, n_layer=1, n_head=1, n_embd=8)
        model = NanoGPT2(config)
        idx = torch.randint(0, config.vocab_size, (1, 4))
        out = model.generate(idx, max_new_tokens=5)
        self.assertEqual(out.shape[1], 9)

    def test_weight_tying(self):
        config = GPT2Config(vocab_size=20, block_size=8, n_layer=1, n_head=1, n_embd=8)
        model = NanoGPT2(config)
        self.assertIs(model.lm_head.weight, model.transformer["wte"].weight)


if __name__ == "__main__":
    unittest.main()


import unittest

import torch

from nanogpt2 import GPT2Config
from nanogpt2.model import CausalSelfAttention


class TestAttention(unittest.TestCase):
    def test_causal_mask_buffer_shape(self):
        config = GPT2Config(vocab_size=10, block_size=6, n_layer=1, n_head=2, n_embd=8)
        attn = CausalSelfAttention(config)
        self.assertEqual(attn.bias.shape, (1, 1, 6, 6))
        self.assertTrue(torch.all(attn.bias[0, 0].triu(1) == 0))


if __name__ == "__main__":
    unittest.main()


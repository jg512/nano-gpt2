import unittest

import torch

from nanogpt2.data import LanguageModelingDataset
from nanogpt2.tokenizer import CharTokenizer


class TestTokenizerAndData(unittest.TestCase):
    def test_char_tokenizer_round_trip(self):
        tokenizer = CharTokenizer.from_text("hello")
        ids = tokenizer.encode("hello")
        self.assertEqual(tokenizer.decode(ids), "hello")

    def test_dataset_batch_shapes(self):
        tokens = torch.arange(20, dtype=torch.long)
        dataset = LanguageModelingDataset(tokens, block_size=5)
        x, y = dataset.get_batch(batch_size=3)
        self.assertEqual(x.shape, (3, 5))
        self.assertEqual(y.shape, (3, 5))
        self.assertTrue(torch.equal(x[:, 1:], y[:, :-1]))


if __name__ == "__main__":
    unittest.main()


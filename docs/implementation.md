# Implementation Walkthrough

## Project Structure

```text
nano-gpt2/
├── nanogpt2/
│   ├── __init__.py
│   ├── checkpoint.py
│   ├── config.py
│   ├── data.py
│   ├── model.py
│   ├── tokenizer.py
│   └── train.py
├── scripts/
│   ├── generate.py
│   └── train_tiny.py
├── tests/
├── docs/
└── README.md
```

## `config.py`

`GPT2Config` defines the architecture:

- `vocab_size`: size of the discrete token vocabulary
- `block_size`: maximum context length
- `n_layer`: number of transformer blocks
- `n_head`: number of attention heads
- `n_embd`: embedding width
- `dropout`: dropout probability

The only structural invariant enforced is that `n_embd` must divide evenly across heads.

## `tokenizer.py`

The tokenizer is intentionally minimal. `CharTokenizer.from_text` builds a vocabulary from all unique characters in a corpus. This keeps the full text-to-ID pipeline transparent.

This differs from GPT-2's byte-level BPE, but it is easier to reason about when reading the code line by line.

## `data.py`

`LanguageModelingDataset` converts a flat stream of token IDs into training examples.

For each random starting offset:

- input `x` is a contiguous window of length `block_size`
- target `y` is the same window shifted left by one token

That implements next-token prediction directly.

## `model.py`

This file contains the actual GPT-2-style network.

### `CausalSelfAttention`

The module uses one linear layer `c_attn` to produce queries, keys, and values together. It then:

1. splits the result into `q`, `k`, and `v`
2. reshapes them into multiple heads
3. computes scaled dot-product attention
4. applies a lower-triangular causal mask
5. normalizes with softmax
6. mixes the values
7. concatenates heads
8. projects back to the residual width

The mask is stored as a registered buffer so it moves with the model across devices and checkpoints without becoming a trainable parameter.

### `MLP`

This is the classic GPT-2 feed-forward block:

- `n_embd -> 4 * n_embd`
- GELU
- `4 * n_embd -> n_embd`

The 4x expansion is historically standard in transformer implementations like GPT-2.

### `Block`

Each block performs:

`x = x + attention(layer_norm(x))`

`x = x + mlp(layer_norm(x))`

That is a pre-norm residual block. It makes the sublayers learn residual updates to the running representation.

### `NanoGPT2`

The full model contains:

- token embeddings `wte`
- positional embeddings `wpe`
- dropout on the input stream
- a stack of transformer blocks
- final layer norm `ln_f`
- output projection `lm_head`

The output head is weight-tied to the token embedding matrix:

`lm_head.weight = wte.weight`

That is a common GPT-family design choice. It reduces parameter count and often improves language modeling quality.

### Forward Pass

The forward pass is:

1. embed tokens
2. add position embeddings
3. apply dropout
4. pass through all transformer blocks
5. apply final layer norm
6. project to vocabulary logits
7. compute cross-entropy if targets are provided

The model returns `(logits, loss)` so it can be used for both training and generation.

### Generation

`generate` repeatedly:

- crops the input to the most recent `block_size` tokens
- computes logits for the current prefix
- keeps only the last-position logits
- optionally applies `top_k`
- samples a token
- appends it

This is the standard autoregressive decoding loop.

## `train.py`

`TrainingConfig` keeps the training loop simple and explicit. `train_model`:

- moves the model to the target device
- samples random subsequences from the dataset
- runs forward and backward passes
- updates parameters with AdamW
- records loss values

This is intentionally much simpler than industrial language model training code.

## `checkpoint.py`

Checkpointing saves:

- the config dictionary
- the model state dict

Loading reconstructs the architecture from the saved config, then restores the weights. This keeps checkpoints self-describing.

## Scripts

### `scripts/train_tiny.py`

This script trains a very small model on repeated sample text. It is not intended to produce a useful language model. It exists to prove that:

- the pipeline works end to end
- the loss decreases
- generation produces in-domain text

### `scripts/generate.py`

This script loads a checkpoint and tokenizer metadata, encodes a prompt, and samples continuation text.

## Important Simplifications

This project intentionally omits many details used in serious GPT-style systems:

- byte-level BPE
- attention KV caching for fast inference
- fused kernels
- flash attention
- gradient accumulation
- mixed precision
- distributed training
- learning-rate schedules and warmup
- evaluation harnesses
- large dataset ingestion

These omissions are deliberate. They remove engineering noise so the transformer itself is easier to understand.


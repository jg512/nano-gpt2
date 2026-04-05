# GPT-2 Theory

## 1. What GPT-2 Is

GPT-2 is a decoder-only transformer trained as an autoregressive language model. Its single task during training is simple:

given tokens `x_1, x_2, ..., x_t`, predict `x_{t+1}`.

That training objective looks modest, but it forces the network to internalize a large amount of structure:

- syntax
- semantics
- long-range dependencies
- style
- discourse patterns
- factual regularities that appear in the data

GPT-2 is not a classifier, retrieval system, or symbolic parser. It is fundamentally a conditional distribution model over token sequences:

`p(x_1, ..., x_T) = product_t p(x_t | x_<t)`

The model breaks the full sequence probability into a chain of next-token probabilities.

## 2. Why Autoregressive Modeling Matters

The autoregressive factorization is attractive because it turns sequence modeling into a repeated supervised learning problem. At every position, the model receives a context and learns to predict the next token.

This has several consequences:

- training data is easy to prepare once text is tokenized
- the objective is dense because every position provides a target
- generation is natural: sample one token, append it, repeat

The cost is that inference is sequential. Each new token depends on all previous tokens, so generation cannot be fully parallelized across time.

## 3. Tokenization

Real GPT-2 uses byte-level BPE. The point of tokenization is to transform raw text into a discrete sequence of IDs. These IDs index into an embedding table.

This project uses a character tokenizer instead. That is not historically accurate to GPT-2, but it keeps the pipeline easy to inspect:

- every character becomes one token
- vocabulary construction is trivial
- encode/decode logic stays readable

The tradeoff is that character tokenization is less efficient and usually requires longer sequences to express the same content.

## 4. Embeddings

Transformers do not operate on discrete token IDs directly. Each token ID is mapped to a dense vector:

`e_t = W_E[x_t]`

GPT-2 also learns a positional embedding for each sequence position:

`p_t = W_P[t]`

The input to the first transformer block is:

`h_t^(0) = e_t + p_t`

Token embeddings tell the model what symbol is present. Positional embeddings tell the model where it appears.

## 5. Self-Attention

Self-attention is the central mechanism in GPT-2. For each token representation `x`, the model computes:

- a query vector `q`
- a key vector `k`
- a value vector `v`

using learned linear projections.

For one attention head:

`Q = X W_Q`

`K = X W_K`

`V = X W_V`

The raw attention scores are:

`S = Q K^T / sqrt(d_k)`

The division by `sqrt(d_k)` keeps the dot products from becoming too large as dimensionality increases.

### Causal Masking

GPT-2 is a decoder-only model, so position `t` is not allowed to look at positions `> t`. This is enforced with a lower-triangular mask. After masking, the model applies softmax:

`A = softmax(mask(S))`

and then aggregates values:

`Y = A V`

The result is a context-sensitive representation of each token, built from the tokens it is allowed to attend to.

## 6. Multi-Head Attention

One attention pattern is usually not enough. GPT-2 uses multiple heads in parallel. Each head can focus on different relationships:

- local syntax
- long-distance references
- separators and formatting
- semantic similarity

The heads are concatenated and projected back to the model dimension.

## 7. Feed-Forward MLP

Each transformer block also includes a position-wise MLP. In GPT-2 style architectures it is typically:

- linear expansion
- GELU nonlinearity
- linear projection back down

This part does not mix information across positions directly. It transforms each position independently after attention has already moved contextual information into the residual stream.

## 8. Residual Connections and LayerNorm

GPT-2 stacks many blocks. Deep networks are hard to optimize without stable pathways for information and gradients. Residual connections help by letting each block learn an update to the existing representation instead of replacing it entirely.

Layer normalization stabilizes activations. In this project, each sublayer is applied in pre-norm style:

- normalize
- apply attention or MLP
- add residual

This matches the common GPT-2 block layout.

## 9. Language Modeling Objective

Training minimizes cross-entropy between predicted logits and the true next tokens.

If the model outputs logits `z_t` at position `t`, then:

`p_t = softmax(z_t)`

and the loss averages `-log p_t[target_t]` across all positions and batch items.

The model never sees an explicit grammar rule, dictionary entry, or symbolic reasoning engine. Everything it learns must be compressed into its parameters because doing so reduces next-token prediction error.

## 10. Text Generation

Once trained, GPT-2 generates by looping:

1. run the model on the current prefix
2. take the logits at the last position
3. convert logits to probabilities
4. sample or choose a next token
5. append it to the sequence

Temperature rescales logits before softmax. Lower temperature makes the distribution sharper. `top_k` sampling truncates the candidate set to the most likely tokens before sampling.

## 11. Why GPT-2 Works So Well

GPT-2 works because the objective is broad enough to force general-purpose internal representations. To predict the next token well, the model must learn:

- linguistic structure
- common world patterns
- document organization
- the effect of local and long context

Transformer attention helps because it gives the model a flexible content-based lookup mechanism over prior tokens. Unlike older RNNs, the path length between distant positions is short in the computation graph.

## 12. GPT-2 Limitations

GPT-2-style models also have important limitations:

- context length is finite
- generation is sequential and slow relative to parallel training
- knowledge is implicit in weights rather than guaranteed retrieval
- training is data hungry
- token prediction is not the same as grounded understanding
- they can hallucinate because they optimize plausibility, not truth

## 13. How This Project Relates to Real GPT-2

This project preserves the central transformer language-modeling logic, so it is close in the sense that the same conceptual machine is present:

- token embeddings
- position embeddings
- masked self-attention
- MLP blocks
- residual stream
- cross-entropy next-token objective

But it departs from full GPT-2 in several ways:

- tiny model size
- character tokenizer instead of byte-level BPE
- no large-scale dataset
- no exact hyperparameter matching
- no production training stack

So `nano-gpt2` is best seen as a didactic miniature of GPT-2, not a reproduction of GPT-2 capability.


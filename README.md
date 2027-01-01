# TensorTonic Solutions

Welcome to my TensorTonic solutions repository!

Here you'll find my solutions to various machine learning and deep learning problems from [TensorTonic](https://tensortonic.com).

## What is TensorTonic?

TensorTonic is a platform where you can implement core algorithms of Machine Learning from scratch.

This repository contains my personal solutions to these problems, automatically synchronized from the platform.

<!-- tensortonic:start -->
# Ollila's TensorTonic Solutions

Verified machine learning implementations completed on [TensorTonic](https://www.tensortonic.com/?utm_source=github&utm_medium=community&utm_campaign=solutions).

<p align="center">
  <img src="https://www.tensortonic.com/api/badge/simiyuollila.svg" alt="TensorTonic Verified Solutions" width="100%" />
</p>

| Problem | Description |
|---|---|
| [Implement Adam Optimizer Step](https://www.tensortonic.com/problems/adam-optimizer?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement one vectorized Adam optimizer step in NumPy with first and second moments, bias correction, and elementwise parameter updates. |
| [Bag-of-Words Vector](https://www.tensortonic.com/problems/bag-of-words?utm_source=github&utm_medium=community&utm_campaign=solutions) | Build a NumPy bag-of-words count vector from an ordered vocabulary while ignoring out-of-vocabulary tokens. |
| [Train a Deterministic BPE Vocabulary](https://www.tensortonic.com/problems/cs336-l01-train-byte-pair-encoding?utm_source=github&utm_medium=community&utm_campaign=solutions) | Choose the highest count with a lexicographic byte-string tie break, assign the next token ID, and replace non-overlapping matches from left to right. |
| [RMSNorm Forward Pass](https://www.tensortonic.com/problems/cs336-l03-rmsnorm-forward?utm_source=github&utm_medium=community&utm_campaign=solutions) | Normalize each final-dimension vector by its root mean square and apply the learned scale without mean subtraction. |
| [Build an Assistant-Only SFT Loss Mask](https://www.tensortonic.com/problems/cs336-l15-assistant-only-sft-mask?utm_source=github&utm_medium=community&utm_campaign=solutions) | Build a shifted supervised-fine-tuning loss mask that trains only on assistant tokens and ignores padding and controls. |
| [Implement Dot Product](https://www.tensortonic.com/problems/dot-product?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement the dot product of equal-length numeric vectors by summing element-wise products without library shortcuts. |
| [Mean, Median, Mode](https://www.tensortonic.com/problems/mean-median-mode?utm_source=github&utm_medium=community&utm_campaign=solutions) | Calculate the mean, median, and deterministic mode of a numeric collection, including tied frequencies. |
| [Normalize 3D Vectors](https://www.tensortonic.com/problems/normalize-3d?utm_source=github&utm_medium=community&utm_campaign=solutions) | Normalize a 3D vector to unit length in NumPy while returning the required result for a zero vector. |
| [Perplexity Computation](https://www.tensortonic.com/problems/perplexity-computation?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute language-model perplexity from token probability distributions and the observed token indices. |
| [Implement Positional Encoding (sin/cos)](https://www.tensortonic.com/problems/positional-encoding?utm_source=github&utm_medium=community&utm_campaign=solutions) | Generate sinusoidal Transformer positional encodings across sequence positions and embedding dimensions, with the formula and tests in the browser. |
| [Implement ReLU Activation](https://www.tensortonic.com/problems/relu-activation?utm_source=github&utm_medium=community&utm_campaign=solutions) | Apply the ReLU activation element-wise by replacing negative values with zero and preserving nonnegative inputs. |
| [Implement Sigmoid in NumPy](https://www.tensortonic.com/problems/sigmoid-numpy?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement a vectorized sigmoid activation in NumPy for scalars, lists, vectors, and matrices, including large positive and negative inputs. |
| [Implement Softmax Function](https://www.tensortonic.com/problems/softmax-function?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement numerically stable softmax by shifting logits before exponentiation and normalizing probabilities. |
| [Compute 3D Vector Norm](https://www.tensortonic.com/problems/vector-norm-3d?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute the Euclidean norm of a 3D vector from the square root of summed squared coordinates. |
| [Attend with a KV Cache](https://www.tensortonic.com/projects/llm-serving-scheduler/serve-kv-cache-attention?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Size the KV Cache](https://www.tensortonic.com/projects/llm-serving-scheduler/serve-kv-cache-capacity?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Causal Self-Attention with a Mask](https://www.tensortonic.com/projects/tiny-gpt/gpt-causal-attention?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Next-Token Cross-Entropy over a Batch](https://www.tensortonic.com/projects/tiny-gpt/gpt-next-token-loss?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Temperature, Top-k and Top-p Sampling Filter](https://www.tensortonic.com/projects/tiny-gpt/gpt-top-k-top-p?utm_source=github&utm_medium=community&utm_campaign=solutions) |  |
| [Scaled Dot-Product Attention](https://www.tensortonic.com/research/transformer/transformers-attention?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement scaled dot-product attention in PyTorch using query-key scores, softmax weights, and value aggregation. |
| [Embedding Layer](https://www.tensortonic.com/research/transformer/transformers-embedding?utm_source=github&utm_medium=community&utm_campaign=solutions) | Create PyTorch token embeddings and scale each lookup by the square root of the Transformer model dimension. |
| [Encoder Block](https://www.tensortonic.com/research/transformer/transformers-encoder-block?utm_source=github&utm_medium=community&utm_campaign=solutions) | Assemble a Transformer encoder block with multi-head attention, residual paths, layer normalization, and a feed-forward network. |
| [Feed-Forward Network](https://www.tensortonic.com/research/transformer/transformers-feed-forward?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement the Transformer's position-wise feed-forward network with two linear projections and a ReLU activation. |
| [Layer Normalization](https://www.tensortonic.com/research/transformer/transformers-layer-normalization?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement Transformer layer normalization in PyTorch using per-token mean, variance, scale, and bias. |
| [Positional Encoding](https://www.tensortonic.com/research/transformer/transformers-positional-encoding?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement sinusoidal Transformer positional encodings in PyTorch with alternating sine and cosine dimensions. |

View my verified ML profile: [TensorTonic profile](https://www.tensortonic.com/profile/simiyuollila?utm_source=github&utm_medium=community&utm_campaign=solutions)
<!-- tensortonic:end -->

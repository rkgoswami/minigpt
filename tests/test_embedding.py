# tests/test_embedding.py

import numpy as np
from model.embeddings import EmbeddingLayer
from model.config import GPTConfig


def test_embedding_single_sequence():
    config = GPTConfig(vocab_size=100, block_size=10, n_embed=16)
    embed_layer = EmbeddingLayer(config)

    # Simulate a tokenized input (1D)
    token_ids = np.array([2, 5, 8, 1, 4])  # length T=5
    out = embed_layer.forward(token_ids)

    assert out.shape == (5, config.n_embed), f"Expected shape (5, {config.n_embed}), got {out.shape}"
    print("✅ test_embedding_single_sequence passed!")


def test_embedding_batch():
    config = GPTConfig(vocab_size=100, block_size=10, n_embed=16)
    embed_layer = EmbeddingLayer(config)

    # Simulate a batch of token sequences (2D)
    token_ids = np.array([
        [2, 5, 8, 1, 4],
        [3, 0, 9, 6, 2]
    ])  # Shape: (2, 5)

    out = embed_layer.forward(token_ids)

    assert out.shape == (2, 5, config.n_embed), f"Expected shape (2, 5, {config.n_embed}), got {out.shape}"
    print("✅ test_embedding_batch passed!")


if __name__ == "__main__":
    test_embedding_single_sequence()
    test_embedding_batch()

# tests/test_attention.py
import numpy as np
from model.attention import MaskedSelfAttention

def test_masked_self_attention():
    np.random.seed(42)

    batch_size = 2
    seq_len = 4
    embed_dim = 8

    x = np.random.randn(batch_size, seq_len, embed_dim)
    msa = MaskedSelfAttention(n_embed=embed_dim, block_size=seq_len)

    out, weights = msa.forward(x)

    assert out.shape == (batch_size, seq_len, embed_dim), "Output shape mismatch"
    assert not np.isnan(out).any(), "Output contains NaNs"
    print("✅ MaskedSelfAttention passed basic test.")

    print("Input (x):")
    print(x[0])  # Only 1 batch

    print("\nAttention Weights (softmaxed scores):")
    np.set_printoptions(precision=3, suppress=True)
    print(weights[0])  # shape: (T, T)

    print("\nOutput of Self-Attention:")
    print(out[0])  # shape: (T, D)

if __name__ == "__main__":
    test_masked_self_attention()

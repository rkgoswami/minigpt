import numpy as np
from model.config import GPTConfig
from model.gpt import GPT

def test_gpt_forward():
    np.random.seed(42)
    B, T = 2, 5  # batch size and sequence length
    vocab_size = 20
    n_embed = 16
    n_layers = 2

    idx = np.random.randint(0, vocab_size, size=(B, T))

    for norm_type in ['pre', 'post']:
        print(f"\nTesting GPT model with norm_type = '{norm_type}'")
        config = GPTConfig(
            vocab_size=vocab_size,
            block_size=T,
            n_layers=n_layers,
            n_heads=4,
            n_embed=n_embed,
            dropout=0.0,
            norm_type=norm_type
        )

        model = GPT(config)
        logits = model.forward(idx)

        assert logits.shape == (B, T, vocab_size), f"Unexpected logits shape for {norm_type}"
        assert not np.isnan(logits).any(), f"NaNs in logits for {norm_type}"
        print(f"GPT forward pass ({norm_type}) passed! Logits:\n", logits)

if __name__ == "__main__":
    test_gpt_forward()

# model/attention.py
import numpy as np

class MaskedSelfAttention:
    def __init__(self, n_embed, block_size):
        self.n_embed = n_embed
        self.block_size = block_size

        # Weight matrices for Q, K, V
        self.Wq = np.random.randn(n_embed, n_embed) * 0.01
        self.Wk = np.random.randn(n_embed, n_embed) * 0.01
        self.Wv = np.random.randn(n_embed, n_embed) * 0.01

        self._cached_params = None

    def _softmax(self, x):
        x = x - np.max(x, axis=-1, keepdims=True)  # for numerical stability
        exp_x = np.exp(x)
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (B, T, D)
        Returns:
            Output tensor of shape (B, T, D)
        """
        B, T, D = x.shape
        assert D == self.n_embed, f"Expected embedding dim {self.n_embed}, got {D}"

        # Linear projections
        Q = x @ self.Wq  # (B, T, D)
        K = x @ self.Wk
        V = x @ self.Wv

        # Scaled dot-product attention scores
        scores = Q @ K.transpose(0, 2, 1) / np.sqrt(D)  # (B, T, T)

        # Causal mask: prevent attending to future tokens
        causal_mask = np.triu(np.ones((T, T)), k=1).astype(bool)
        scores[:, causal_mask] = -np.inf

        # Attention weights
        weights = self._softmax(scores)  # (B, T, T)

        # Apply attention weights to values
        output = weights @ V  # (B, T, D)
        return output, weights

    def get_parameters(self):
        if self._cached_params is None:
            self._cached_params = [
                {'name': 'Wq', 'param': self.Wq, 'grad': np.zeros_like(self.Wq)},
                {'name': 'Wk', 'param': self.Wk, 'grad': np.zeros_like(self.Wk)},
                {'name': 'Wv', 'param': self.Wv, 'grad': np.zeros_like(self.Wv)},
            ]
        return self._cached_params

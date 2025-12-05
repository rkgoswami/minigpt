import numpy as np

class LayerNorm:
    def __init__(self, n_embed, eps=1e-5):
        self.eps = eps
        self.n_embed = n_embed
        # Learnable parameters (broadcastable over batch and time)
        self.gamma = np.ones((1, 1, n_embed))
        self.beta = np.zeros((1, 1, n_embed))

        self._cached_params = None

    def forward(self, x):
        """
        x: (B, T, D)
        """
        mean = np.mean(x, axis=-1, keepdims=True)         # (B, T, 1)
        var = np.var(x, axis=-1, keepdims=True)           # (B, T, 1)
        x_norm = (x - mean) / np.sqrt(var + self.eps)     # (B, T, D)
        return self.gamma * x_norm + self.beta            # (B, T, D)

    def get_parameters(self):
        if self._cached_params is None:
            self._cached_params = [
                {'param': self.gamma, 'grad': np.zeros_like(self.gamma), 'name': 'gamma'},
                {'param': self.beta, 'grad': np.zeros_like(self.beta), 'name': 'beta'}
            ]
        return self._cached_params

import numpy as np

class MLP:
    def __init__(self, n_embed):
        self.n_embed = n_embed
        self.hidden_dim = 4 * n_embed

        self.W1 = np.random.randn(n_embed, self.hidden_dim) * 0.01 # Feedforward hidden
        self.b1 = np.zeros((self.hidden_dim,))

        self.W2 = np.random.randn(self.hidden_dim, n_embed) * 0.01 # Project back to n_embed
        self.b2 = np.zeros((n_embed,))

        self._cached_params = None

    def gelu(self, x):
        return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))

    def forward(self, x):
        h = self.gelu(x @ self.W1 + self.b1)
        out = h @ self.W2 + self.b2
        return out

    def get_parameters(self):
        if self._cached_params is None:
            self._cached_params = [
                {'param': self.W1, 'grad': np.zeros_like(self.W1), 'name': 'W1'},
                {'param': self.b1, 'grad': np.zeros_like(self.b1), 'name': 'b1'},
                {'param': self.W2, 'grad': np.zeros_like(self.W2), 'name': 'W2'},
                {'param': self.b2, 'grad': np.zeros_like(self.b2), 'name': 'b2'}
            ]
        return self._cached_params

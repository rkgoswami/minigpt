import numpy as np


class EmbeddingLayer:
    def __init__(self, config):
        self.vocab_size = config.vocab_size
        self.block_size = config.block_size
        self.n_embed = config.n_embed

        '''
            This 'random.randn' will return a sample (or samples) from the “standard normal” distribution. 
            Q. Why multiply with 0.01?
                - It give will give normal distributed data keep the mean = 0 and std as 0.01
                - Thus keeping values small (centered near zero)
            Q. Why small value helps?
                - Stable Forward Pass
                    - Starting with large embedding may exploded the activation in further layer 
                    - Thus smaller value keep the initial layers in reasonable range
                - Smooth Backpropagation
                    - Gradients are better behaved at beginning of training
                    - Avoid vanishing or exploding gradients
                - Common practice
        '''
        # Token embedding table (V x d)
        self.token_embeddings = np.random.randn(self.vocab_size, self.n_embed) * 0.01

        # Positional embedding table (T x d)
        self.positional_embeddings = np.random.randn(self.block_size, self.n_embed) * 0.01

        self._cached_params = None

    def get_parameters(self):
        if self._cached_params is None:
            self._cached_params = [
                {'param': self.token_embeddings, 'grad': np.zeros_like(self.token_embeddings), 'name': 'token_embeddings'},
                {'param': self.positional_embeddings, 'grad': np.zeros_like(self.positional_embeddings), 'name': 'positional_embeddings'}
            ]
        return self._cached_params

    def forward(self, token_indices):
        """
        :param token_indices: shape (T,) or (B, T) - sequence of token indices
        :return: shape (T, n_embed) or (B, T, n_embed) - embeddings
        """
        if token_indices.ndim == 1:
            T = len(token_indices)
            assert T <= self.block_size, "Input sequence too long"
            token_vecs = self.token_embeddings[token_indices]         # (T, d)
            pos_vecs = self.positional_embeddings[:T]                 # (T, d)
            return token_vecs + pos_vecs                              # (T, d)

        elif token_indices.ndim == 2:
            B, T = token_indices.shape
            assert T <= self.block_size, "Input sequence too long"
            token_vecs = self.token_embeddings[token_indices]         # (B, T, d)
            pos_vecs = self.positional_embeddings[:T]                 # (T, d)
            pos_vecs = np.broadcast_to(pos_vecs, (B, T, self.n_embed))# (B, T, d)
            return token_vecs + pos_vecs                              # (B, T, d)

        else:
            raise ValueError("Input token_indices should be 1D or 2D")



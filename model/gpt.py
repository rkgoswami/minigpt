import numpy as np
from model.embeddings import EmbeddingLayer
from model.transformer import TransformerBlock
from utils.layer_norm import LayerNorm


class GPT:
    def __init__(self, config):
        self.config = config
        self.vocab_size = config.vocab_size
        self.n_embed = config.n_embed
        self.block_size = config.block_size
        self.n_layers = config.n_layers

        self.norm_type = config.norm_type  # "pre" or "post"
        self.embeddings = EmbeddingLayer(config)

        # Create a stack of transformer blocks
        self.transformer_blocks = [
            TransformerBlock(self.n_embed, self.block_size, self.norm_type)
            for _ in range(self.n_layers)
        ]

        # Final layer norm before output
        self.ln_f = LayerNorm(config.n_embed)

        self.W_proj = np.random.randn(self.n_embed, self.vocab_size) * 0.01
        self.b_proj = np.zeros((1, 1, self.vocab_size))

        # cache for parameters list
        self._cached_params = None

    def forward(self, idx):
        # idx: (B, T) integers
        # Get token + position embeddings
        x = self.embeddings.forward(idx)  # (B, T, D) or (T, d)

        # Pass through transformer blocks sequentially
        for block in self.transformer_blocks:
            x = block.forward(x)  # (B, T, D)

        # Final layer norm
        x = self.ln_f.forward(x)  # shape (B, T, d) or (T, d)

        # Project to vocab logits
        logits = x @ self.W_proj  # (T, vocab_size) or (B, T, vocab_size)
        logits += self.b_proj     # broadcast bias

        return logits  # raw logits (no softmax here)

    def get_parameters(self):
        if self._cached_params is None:
            params = []

            # Embedding Layer params
            params.extend(self.embeddings.get_parameters())

            # Transformer block params
            for block in self.transformer_blocks:
                params.extend(block.get_parameters())

            # Final norm layer params
            params.extend(self.ln_f.get_parameters())

            # Projection layer params
            params.append({'param': self.W_proj, 'grad': np.zeros_like(self.W_proj), 'name': 'W_proj'})
            params.append({'param': self.b_proj, 'grad': np.zeros_like(self.b_proj), 'name': 'b_proj'})


            self._cached_params = params

        return self._cached_params


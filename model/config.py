# Hyperparameter and model Setting
class GPTConfig:
    def __init__(
            self,
            vocab_size=50257,   # No of tokens in vocabulary,
            block_size=128,     # Max sequence length,
            n_layers=4,         # Transformer blocks
            n_heads=4,          # Attention heads
            n_embed=128,        # Embedding dimension
            dropout=0.1,        # Dropout for regularization
            norm_type="post"
    ):
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.n_embed = n_embed
        self.dropout = dropout
        self.norm_type = norm_type



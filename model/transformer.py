from model.attention import MaskedSelfAttention
from model.mlp import MLP
from utils.layer_norm import LayerNorm

class TransformerBlock:
    def __init__(self, n_embed, block_size, norm_type):
        self.n_embed = n_embed
        self.block_size = block_size
        self.norm_type = norm_type

        self.attn = MaskedSelfAttention(n_embed, block_size)
        self.ln1 = LayerNorm(n_embed)
        self.ln2 = LayerNorm(n_embed)
        self.mlp = MLP(n_embed)

        # cache for parameters list
        self._cached_params = None

    def forward(self, x):
        if self.norm_type == "pre":
            x_norm = self.ln1.forward(x)
            attn_out, _ = self.attn.forward(x_norm)
            x = x + attn_out

            x_norm = self.ln2.forward(x)
            ff = self.mlp.forward(x_norm)
            x = x + ff
        else:  # post-norm
            attn_out, _ = self.attn.forward(x)
            x = self.ln1.forward(x + attn_out)

            ff = self.mlp.forward(x)
            x = self.ln2.forward(x + ff)

        return x

    def get_parameters(self):
        if self._cached_params is None:
            params = []
            params.extend(self.ln1.get_parameters())
            params.extend(self.ln2.get_parameters())
            params.extend(self.attn.get_parameters())
            params.extend(self.mlp.get_parameters())
            self._cached_params = params

        return self._cached_params

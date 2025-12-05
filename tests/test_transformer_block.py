# import numpy as np
# from model.transformer import TransformerBlock
#
# def test_transformer_block():
#     np.random.seed(42)
#     B, T, D = 1, 5, 8
#     x = np.random.randn(B, T, D)  # Add batch dimension
#
#     block = TransformerBlock(n_embed=D, block_size=T)
#     out = block.forward(x)
#
#     assert out.shape == (B, T, D)
#     print("TransformerBlock forward pass passed!:: ", out)
#
# if __name__ == "__main__":
#     test_transformer_block()

import numpy as np

from model.transformer import TransformerBlock


def test_transformer_block():
    np.random.seed(42)
    B, T, D = 1, 5, 8
    x = np.random.randn(B, T, D)

    # Test for both norm types
    for norm_type in ['pre', 'post']:
        print(f"Testing TransformerBlock with norm_type = '{norm_type}'")
        block = TransformerBlock(n_embed=D, block_size=T, norm_type=norm_type)
        out = block.forward(x)

        assert out.shape == (B, T, D), f"Unexpected output shape for {norm_type}"
        assert not np.isnan(out).any(), f"NaN encountered in output for {norm_type}"
        print(f"✅ TransformerBlock forward pass ({norm_type}) passed!")
        print("Output:\n", out)

if __name__ == "__main__":
    test_transformer_block()

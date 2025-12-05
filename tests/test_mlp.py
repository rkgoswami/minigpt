import numpy as np
from model.mlp import MLP

def test_mlp_forward():
    np.random.seed(42)

    batch_size = 2
    input_dim = 8
    hidden_dim = 32

    mlp = MLP(input_dim)
    x = np.random.randn(batch_size, input_dim)

    out = mlp.forward(x)

    assert out.shape == (batch_size, input_dim), f"Output shape expected {(batch_size, input_dim)}, got {out.shape}"
    print("MLP forward pass test passed!")
    print("Output:\n", out)

if __name__ == "__main__":
    test_mlp_forward()



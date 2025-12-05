# import numpy as np
#
# def layer_norm(x, eps=1e-5):
#     mean = np.mean(x, axis=-1, keepdims=True)
#     var = np.var(x, axis=-1, keepdims=True)
#     return (x - mean) / np.sqrt(var + eps)

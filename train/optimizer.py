import numpy as np


class SGDOptimizer:
    def __init__(self, parameters, lr=1e-3):
        self.parameters = parameters  # list of dicts with 'param' and 'grad'
        self.lr = lr

        # Initialize gradients to zero arrays at start
        for p in self.parameters:
            p['grad'] = np.zeros_like(p['param'])

    def zero_grad(self):
        # Reset gradients to zeros before backward pass
        for p in self.parameters:
            p['grad'].fill(0)  # More efficient than reassigning

    def step(self):
        for p in self.parameters:
            if p['grad'] is not None:
                p['param'] -= self.lr * p['grad']

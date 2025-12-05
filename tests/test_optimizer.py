import numpy as np

from train.optimizer import SGDOptimizer


def test_sgd_optimizer():
    np.random.seed(0)
    param = np.random.randn(3, 3)
    grad = np.ones_like(param)  # pretend gradient is all ones

    parameters = [{'param': param.copy(), 'grad': grad.copy()}]

    optimizer = SGDOptimizer(parameters, lr=0.1)

    # Check initial gradients zeroed by constructor
    for p in optimizer.parameters:
        assert np.all(p['grad'] == 0), "Gradients should be zeroed at init"

    # Manually set gradients to 1 for test step
    for p in optimizer.parameters:
        p['grad'] = np.ones_like(p['param'])

    # Perform one step of SGD
    optimizer.step()

    expected = param - 0.1 * np.ones_like(param)
    np.testing.assert_allclose(optimizer.parameters[0]['param'], expected, rtol=1e-5)

    # Zero gradients
    optimizer.zero_grad()
    for p in optimizer.parameters:
        assert np.all(p['grad'] == 0), "Gradients should be zero after zero_grad"

    print("SGDOptimizer tests passed.")

if __name__ == "__main__":
    test_sgd_optimizer()

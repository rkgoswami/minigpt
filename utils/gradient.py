import numpy as np

def numerical_gradient(f, param, epsilon=1e-5):
    grad = np.zeros_like(param)
    it = np.nditer(param, flags=['multi_index'], op_flags=[['readwrite']])
    while not it.finished:
        idx = it.multi_index
        old_val = param[idx]

        param[idx] = old_val + epsilon
        fx_plus = f()

        param[idx] = old_val - epsilon
        fx_minus = f()

        grad[idx] = (fx_plus - fx_minus) / (2 * epsilon)

        param[idx] = old_val
        it.iternext()
    return grad


def numerical_gradient_model(model, x, y, loss_fn, epsilon=1e-5):
    print("Inside: numerical_gradient_model")

    grads = {}
    params = model.get_parameters()  # this is a list of param dicts
    # print("params:: ", params)

    for param_dict in params:
        name = param_dict['name']
        param = param_dict['param']

        print("Processing for param name as: ", name)

        def loss_fn_wrapper():
            return loss_fn(model.forward(x), y)

        grads[name] = numerical_gradient(loss_fn_wrapper, param, epsilon)

    return grads


def apply_gradients(model, grads):
    """
    Apply gradients (e.g., from numerical_gradient_model) to model parameters.

    Args:
        model: Model object exposing get_parameters()
        grads: Dict mapping parameter names to gradient arrays
    """
    for param_dict in model.get_parameters():
        name = param_dict['name']
        param_dict['grad'][...] = grads.get(name, np.zeros_like(param_dict['grad']))


def numerical_gradient_check(model, x, y, loss_fn, epsilon=1e-5, tol=1e-4, verbose=True):
    """
    Checks analytical vs numerical gradients computed using numerical_gradient_model().
    """
    def loss_fn_wrapper():
        logits = model.forward(x)
        return loss_fn(logits, y)

    numerical_grads = numerical_gradient_model(model, x, y, loss_fn_wrapper, epsilon)

    # Compare with analytical grads
    max_diff = 0.0
    for param_dict in model.get_parameters():
        name = param_dict['name']
        grad_analytical = param_dict['grad']
        grad_numerical = numerical_grads[name]

        diff = np.abs(grad_analytical - grad_numerical)
        max_param_diff = diff.max()

        if verbose:
            print(f"Gradient check for param '{name}': max abs diff = {max_param_diff:.6e}")

        max_diff = max(max_diff, max_param_diff)

        if max_param_diff > tol:
            raise ValueError(
                f"Gradient mismatch in param '{name}': max diff {max_param_diff:.2e} > tol {tol}"
            )

    if verbose:
        print(f"All gradients match within tolerance {tol}. Max diff: {max_diff:.6e}")

# import numpy as np
#
# def cross_entropy_loss(logits, targets):
#     """
#     logits: (B, T, V) - raw scores
#     targets: (B, T) - ground truth token indices
#     returns: scalar loss
#     """
#     B, T, V = logits.shape
#
#     # Flatten logits and targets for simpler indexing
#     logits_flat = logits.reshape(-1, V)       # (B*T, V)
#     targets_flat = targets.flatten()          # (B*T,)
#
#     # Convert logits to probabilities (softmax)
#     logits_exp = np.exp(logits_flat - np.max(logits_flat, axis=1, keepdims=True))
#     probs = logits_exp / np.sum(logits_exp, axis=1, keepdims=True)
#
#     # Negative log likelihood loss
#     log_probs = -np.log(probs[range(B * T), targets_flat] + 1e-9)
#     loss = np.mean(log_probs)
#     return loss


import numpy as np

def cross_entropy_loss(logits, targets, eps=1e-12):
    """
    Compute cross entropy loss given raw logits and target indices.

    logits: np.array of shape (B, T, V) -- raw scores from model
    targets: np.array of shape (B, T) -- integer indices in [0, V-1]
    eps: float -- small value to avoid log(0)

    Returns:
        scalar loss averaged over batch and sequence
    """

    # Shift logits for numerical stability
    logits_shifted = logits - np.max(logits, axis=-1, keepdims=True)  # (B, T, V)
    exp_logits = np.exp(logits_shifted)
    probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)  # (B, T, V)

    B, T = targets.shape
    # Pick the probabilities for the correct classes
    correct_probs = probs[np.arange(B)[:, None], np.arange(T), targets]

    # Compute average negative log likelihood
    loss = -np.mean(np.log(correct_probs + eps))
    return loss

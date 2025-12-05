import numpy as np

def sample(gpt, idx, max_new_tokens, temperature=1.0):
    """
    Generate next tokens from the model.

    idx: (B, T) array of current tokens
    """
    for _ in range(max_new_tokens):
        # If sequence too long, truncate to block_size
        idx_cond = idx if idx.shape[1] <= gpt.block_size else idx[:, -gpt.block_size:]

        logits = gpt.forward(idx)  # (B, T, vocab_size)
        logits = logits[:, -1, :] / temperature  # (B, vocab_size) for last token

        probs = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        probs /= np.sum(probs, axis=-1, keepdims=True)

        next_token = np.array([
            np.random.choice(gpt.vocab_size, p=probs[b]) for b in range(probs.shape[0])
        ])

        next_token = next_token[:, None]  # shape (B, 1)
        idx = np.concatenate((idx, next_token), axis=1)  # append token

    return idx

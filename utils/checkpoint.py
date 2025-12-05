import numpy as np

def save_checkpoint(model, optimizer, epoch, path='checkpoint.npz'):
    """
    Save model parameters and optimizer state to a .npz file.
    """
    params = model.get_parameters()  # list of dicts with 'param'
    # Extract just the arrays for saving
    param_arrays = {p['name']: p['param'] for p in params}

    # Extract optimizer state if any (extend this if optimizer has more state)
    # Here assuming optimizer just has learning rate; extend as needed.
    opt_state = {'lr': optimizer.lr}

    # Save all into one npz archive
    np.savez_compressed(path, epoch=epoch, **param_arrays, **opt_state)
    print(f"Checkpoint saved at epoch {epoch} to {path}")

def load_checkpoint(model, optimizer, path='checkpoint.npz'):
    """
    Load model parameters and optimizer state from a .npz file.
    """
    checkpoint = np.load(path)
    epoch = checkpoint['epoch'].item() if 'epoch' in checkpoint else None

    params = model.get_parameters()
    for p in params:
        name = p['name']
        if name in checkpoint:
            # Update parameters in-place
            p['param'][...] = checkpoint[name]
        else:
            print(f"Warning: Parameter '{name}' not found in checkpoint.")

    # Load optimizer state
    if 'lr' in checkpoint:
        optimizer.lr = checkpoint['lr'].item()

    print(f"Checkpoint loaded from {path} (epoch {epoch})")
    return epoch

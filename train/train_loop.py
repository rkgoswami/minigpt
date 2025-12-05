import numpy as np
import logging
import os

from utils.checkpoint import save_checkpoint
from utils.gradient import numerical_gradient_model
from utils.logger import setup_logger

logger = logging.getLogger('train_logger')
if not logger.hasHandlers():
    logger = setup_logger('train_logger')

def train_step(model, dataset, optimizer, loss_fn, batch_size=4):
    optimizer.zero_grad()

    x, y = dataset.get_batch('train', batch_size)
    logits = model.forward(x)
    loss = loss_fn(logits, y)

    # Here you would usually call model.backward() or optimizer.backward()
    # But assuming no autograd, replace with numerical gradient or direct grads:

    grads = numerical_gradient_model(model, x, y, loss_fn)

    for param_dict in model.get_parameters():
        name = param_dict['name']
        param_dict['grad'][...] = grads.get(name, np.zeros_like(param_dict['grad']))

    optimizer.step()
    return loss

def validate(model, dataset, loss_fn, batch_size=4):
    x_val, y_val = dataset.get_batch('val', batch_size)
    logits = model.forward(x_val)
    val_loss = loss_fn(logits, y_val)
    return val_loss

def train_loop(model, dataset, optimizer, loss_fn, epochs=5, batch_size=4, log_interval=10, verbose=True):

    np.random.seed(42)
    os.makedirs("checkpoints", exist_ok=True)

    for epoch in range(epochs):
        losses = []
        n_steps = len(dataset.train_data) // batch_size

        for step in range(n_steps):
            loss = train_step(model, dataset, optimizer, loss_fn, batch_size)
            losses.append(loss)

            if verbose and step % log_interval == 0:
                avg_loss = np.mean(losses[-log_interval:])
                logger.info(f"Epoch {epoch+1}, Step {step}, Avg Loss: {avg_loss:.4f}")

        avg_epoch_loss = np.mean(losses)
        val_loss = validate(model, dataset, loss_fn, batch_size)

        if verbose:
            logger.info(f"Epoch {epoch+1} completed. Avg Train Loss: {avg_epoch_loss:.4f}, Val Loss: {val_loss:.4f}")

        save_checkpoint(model, optimizer, epoch, path=f"checkpoints/epoch_{epoch+1}.npz")

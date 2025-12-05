from types import SimpleNamespace

import numpy as np
import os

from data.tokenizer import BPETokenizer, get_tokenizer
from model.gpt import GPT
from train.dataset import TextDataset
from train.loss import cross_entropy_loss
from train.optimizer import SGDOptimizer
from train.train_loop import train_loop
from utils.checkpoint import save_checkpoint
from utils.gradient import numerical_gradient_model, apply_gradients
from utils.logger import setup_logger


def run_sanity_checks(model, dataset, batch_size, loss_fn, logger, optimizer):
    logger.info("Running run_sanity_checks...")
    x, y = dataset.get_batch('train', batch_size)
    logits = model.forward(x)
    logger.info(f"Forward pass output shape: {logits.shape}")

    logger.info("Running numerical gradient check...")
    grads = numerical_gradient_model(model, x, y, loss_fn)
    apply_gradients(model, grads)

    optimizer.step()
    logger.info("Done run_sanity_checks...")


def main():
    np.random.seed(42)
    logger = setup_logger('train_logger')

    # Hyperparameters
    block_size = 8     # 64
    epochs = 3
    batch_size = 8
    learning_rate = 1e-2

    # Select the tokenization class
    tokenizer = get_tokenizer("bpe", vocab_size=100)

    # perform tokenization for given text data set
    dataset = TextDataset("data/raw_corpus.txt", tokenizer, block_size=block_size)

    config = SimpleNamespace(
        vocab_size=tokenizer.vocab_size,
        block_size=block_size,
        n_layers=2,                 #  4
        n_heads=2,                  #  4
        n_embed=64,                 # 128
        norm_type='pre'
    )

    model = GPT(config)
    optimizer = SGDOptimizer(model.get_parameters(), lr=learning_rate)

    # Run basic sanity checks
    run_sanity_checks(model, dataset, batch_size, cross_entropy_loss, logger, optimizer)

    # Train the model
    train_loop(
        model,
        dataset,
        optimizer,
        epochs=epochs,
        batch_size=batch_size,
        loss_fn=cross_entropy_loss,
        verbose=True
    )

    # Save final checkpoint
    os.makedirs("checkpoints", exist_ok=True)
    save_checkpoint(model, optimizer, epoch=epochs, path="checkpoints/final_model.npz")


if __name__ == "__main__":
    main()

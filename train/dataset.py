# import numpy as np
# from data.tokenizer import CharTokenizer, get_tokenizer
#
#
# class TextDataset:
#     def __init__(self, file_path, block_size=128, split_ratio=0.9):
#         with open(file_path, "r", encoding="utf-8") as f:
#             self.raw_text = f.read()
#
#         #self.tokenizer = CharTokenizer(self.raw_text)
#
#         self.tokenizer = get_tokenizer("bpe", self.raw_text, vocab_size=100)
#
#         self.data = np.array(self.tokenizer.encode(self.raw_text), dtype=np.int32)
#         split_idx = int(len(self.data) * split_ratio)
#         self.train_data = self.data[:split_idx]
#         self.val_data = self.data[split_idx:]
#
#         self.block_size = block_size
#
#     def get_batch(self, split='train', batch_size=4):
#         data = self.train_data if split == 'train' else self.val_data
#
#         ix = np.random.randint(0, len(data) - self.block_size - 1, size=batch_size)
#
#         x = np.stack([data[i: i + self.block_size] for i in ix])
#         y = np.stack([data[i+1: i + self.block_size+1] for i in ix])
#
#         return x,y
#
#     def vocab_size(self):
#         return self.tokenizer.vocab_size
#
#     def decode(self, idx_seq):
#         return self.tokenizer.decode(idx_seq)


import hashlib
import os

import numpy as np


class TextDataset:
    def __init__(self, file_path, tokenizer, block_size=128, split_ratio=0.9, cache_dir="cache", force_retokenize=False):
        self.file_path = file_path
        self.block_size = block_size
        self.split_ratio = split_ratio
        self.cache_dir = cache_dir
        self.force_retokenize = force_retokenize

        os.makedirs(self.cache_dir, exist_ok=True)

        self.raw_text = self._load_text()

        tokenizer.build_vocab(self.raw_text)
        self.tokenizer = tokenizer

        self.data = self._load_or_tokenize()
        self._split_data()

    def _load_text(self):
        with open(self.file_path, "r", encoding="utf-8") as f:
            return f.read()

    def _get_cache_path(self):
        # Use hash of text content to create unique cache filename
        file_hash = hashlib.md5(self.raw_text.encode('utf-8')).hexdigest()
        return os.path.join(self.cache_dir, f"tokenized_{file_hash}.npy")

    def _load_or_tokenize(self):
        cache_path = self._get_cache_path()
        if os.path.exists(cache_path) and not self.force_retokenize:
            print(f"[INFO] Loading tokenized data from cache: {cache_path}")
            data = np.load(cache_path)
        else:
            print(f"[INFO] Tokenizing data {'(forced)' if self.force_retokenize else ''} and saving to cache: {cache_path}")
            data = np.array(self.tokenizer.encode(self.raw_text), dtype=np.int32)
            np.save(cache_path, data)
        return data

    def _split_data(self):
        split_idx = int(len(self.data) * self.split_ratio)
        self.train_data = self.data[:split_idx]
        self.val_data = self.data[split_idx:]

    def get_batch(self, split='train', batch_size=4):
        data = self.train_data if split == 'train' else self.val_data
        if len(data) < self.block_size + 1:
            raise ValueError(f"Data length {len(data)} is too short for block size {self.block_size}")

        ix = np.random.randint(0, len(data) - self.block_size - 1, size=batch_size)
        x = np.stack([data[i: i + self.block_size] for i in ix])
        y = np.stack([data[i+1: i + self.block_size+1] for i in ix])
        return x, y

    def vocab_size(self):
        return self.tokenizer.vocab_size

    def decode(self, idx_seq):
        return self.tokenizer.decode(idx_seq)

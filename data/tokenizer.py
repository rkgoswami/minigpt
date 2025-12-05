# Bit Pair Encoding (BPE) used in GTP

import re
from collections import defaultdict, Counter

class CharTokenizer:
    def __init__(self):
        self.stoi = {}
        self.itos = {}

    def build_vocab(self, textinput):
        chars = sorted(list(set(textinput)))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}

    def encode(self, s):
        return [self.stoi[c] if c in self.stoi else self.stoi.get('<unk>', 0) for c in s]

    def decode(self, indices):
        return ''.join([self.itos[i] if i in self.itos else '<unk>' for i in indices])

    @property
    def vocab_size(self):
        return len(self.stoi)


class BPETokenizer:
    def __init__(self, vocab_size=100):
        self.vocab_size_target = vocab_size
        self.word_frequency = None
        self.vocab = {}
        self.rev_vocab = {}
        self.bpe_merges = []

    def build_vocab(self, textinput):
        self.word_frequency = Counter(textinput.strip().split())
        tokens = {" ".join(word) + " </w>": freq for word, freq in self.word_frequency.items()}

        while len(self.vocab) < self.vocab_size_target:
            pairs = self.get_stats(tokens)
            if not pairs:
                break
            best = max(pairs, key=pairs.get)
            self.bpe_merges.append(best)
            pattern = re.escape(" ".join(best))
            replacement = "".join(best)

            new_tokens = {}
            for word, freq in tokens.items():
                new_word = re.sub(rf'(?<!\S){pattern}(?!\S)', replacement, word)
                new_tokens[new_word] = freq
            tokens = new_tokens

        vocab_set = set()
        for word in tokens:
            vocab_set.update(word.split())
        self.vocab = {tok: i for i, tok in enumerate(sorted(vocab_set))}
        self.rev_vocab = {i: tok for tok, i in self.vocab.items()}

    def get_stats(self, tokens):
        pairs = defaultdict(int)
        for word, freq in tokens.items():
            symbols = word.split()
            for i in range(len(symbols) - 1):
                pairs[(symbols[i], symbols[i + 1])] += freq
        return pairs

    def encode(self, text):
        tokens = text.strip().split()
        encoded = []
        for word in tokens:
            chars = list(word) + ["</w>"]
            while True:
                pairs = [(chars[i], chars[i + 1]) for i in range(len(chars) - 1)]
                merge_candidates = [pair for pair in pairs if pair in self.bpe_merges]
                if not merge_candidates:
                    break
                for merge in self.bpe_merges:
                    if merge in pairs:
                        idx = pairs.index(merge)
                        chars = chars[:idx] + ["".join(merge)] + chars[idx + 2:]
                        break
            encoded.extend([self.vocab[c] for c in chars if c in self.vocab])
        return encoded

    def decode(self, indices):
        tokens = [self.rev_vocab.get(i, "<unk>") for i in indices]
        words = []
        word = ""
        for tok in tokens:
            if tok == "</w>":
                words.append(word)
                word = ""
            else:
                word += tok
        if word:
            words.append(word)
        return " ".join(words)

    @property
    def vocab_size(self):
        return len(self.vocab)


def get_tokenizer(name, **kwargs):
    if name == "char":
        return CharTokenizer()
    elif name == "bpe":
        return BPETokenizer(**kwargs)
    else:
        raise ValueError(f"Unknown tokenizer: {name}")


if __name__ == '__main__':
    text = "hello world"
    charTokenizer = get_tokenizer("char")

    charTokenizer.build_vocab("hello")
    encodedTokens = charTokenizer.encode(text)
    print("Encoded: ", encodedTokens)
    print("Decoded: ", charTokenizer.decode(encodedTokens))



    text = "low lower newest new low widest"
    bpeTokenizer = get_tokenizer("bpe", vocab_size=100)
    bpeTokenizer.build_vocab(text)

    test_input = "lower widest low"
    encoded = bpeTokenizer.encode(test_input)
    print("Encoded:", encoded)
    print("Decoded:", bpeTokenizer.decode(encoded))
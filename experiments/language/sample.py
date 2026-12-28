"""Sample from the saved character counts by simulating a tree of controlled Ry gates."""
import argparse
from pathlib import Path

import numpy as np

if __package__:
    from .verse import N, next_angles, state
else:
    from verse import N, next_angles, state


class Verse:
    def __init__(self):
        with np.load(Path(__file__).with_name("verse_model.npz")) as archive:
            self.vocab = str(archive["vocab"])
            self.idx = {ch: k for k, ch in enumerate(self.vocab)}
            self.counts = archive["counts"].astype("f")
            self.triples = archive["triples"].astype("f")
            self.row = {int(key): i for i, key in enumerate(archive["keys"])}
            self.prior = archive["prior"]

    def probabilities(self, text):
        if not text:
            raise ValueError("Supply at least one character")
        last = self.idx.get(text[-1], 0)
        p = state(next_angles(self.counts[last], self.prior, 34.0)) ** 2
        if len(text) > 1:
            key = self.idx.get(text[-2], 0) * N + last
            if key in self.row:
                p = state(next_angles(self.triples[self.row[key]], p.astype("f"), 18.0)) ** 2
        return p / p.sum()

    def complete(self, prefix, rng):
        text = prefix
        while len(text) < 5:
            p = self.probabilities(text)
            p[0] = 0  # Do not display the unknown character.
            p[[self.idx.get(ch, 0) for ch in text]] = 0
            top = np.argsort(-p)[:28]
            weights = p[top] ** 1.23
            text += self.vocab[rng.choice(top, p=weights / weights.sum())]
        return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", nargs="?", default="明月")
    parser.add_argument("--seed", type=int, default=33)
    args = parser.parse_args()
    model = Verse()
    if not 1 <= len(args.prefix) <= 4 or any(not model.idx.get(ch) for ch in args.prefix):
        parser.error("请输入词表内的 1 至 4 个汉字，繁体字优先。")
    rng = np.random.default_rng(args.seed)
    for _ in range(6):
        print(model.complete(args.prefix, rng))

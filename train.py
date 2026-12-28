"""Train the network on handwritten digits and save the weights for the web page."""
import json
from pathlib import Path

import numpy as np

from network import Network


def load(folder):
    x, y = [], []
    for digit in range(10):
        data = json.loads((folder / f"{digit}.json").read_text())["data"]
        images = np.array(data).reshape(-1, 784)
        x.append(images)
        y += [digit] * len(images)
    return np.vstack(x), np.array(y)


def shift(batch, rng):
    """Move each batch up to 2 pixels, so position matters less."""
    dy, dx = rng.integers(-2, 3, 2)
    return np.roll(batch.reshape(-1, 28, 28), (dy, dx), axis=(1, 2)).reshape(-1, 784)


def main(folder=Path("data"), epochs=30):
    x, y = load(folder)
    rng = np.random.default_rng(1)
    order = rng.permutation(len(y))
    x, y = x[order], y[order]
    split = int(len(y) * 0.85)
    net = Network()
    velocity = [np.zeros_like(p) for p in net.params]
    for epoch in range(epochs):
        lr = 0.1 * 0.93 ** epoch
        for i in rng.permutation(np.arange(0, split, 64)):
            end = min(i + 64, split)
            _, grads = net.loss_and_grads(shift(x[i:end], rng), y[i:end])
            for p, v, g in zip(net.params, velocity, grads):
                v *= 0.9
                v -= lr * g
                p += v
        accuracy = (net.forward(x[split:])[1].argmax(1) == y[split:]).mean()
        print(f"epoch {epoch + 1:2d}  test accuracy {accuracy:.2%}")
    weights = {k: np.round(getattr(net, k), 4).tolist() for k in ("w1", "b1", "w2", "b2")}
    Path("weights.js").write_text("const WEIGHTS = " + json.dumps(weights, separators=(",", ":")) + ";\n")


if __name__ == "__main__":
    main()

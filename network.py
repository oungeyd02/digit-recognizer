"""A two-layer neural network written with NumPy only."""
import numpy as np


class Network:
    def __init__(self, inputs=784, hidden=128, outputs=10, seed=0):
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0, np.sqrt(2 / inputs), (inputs, hidden))
        self.b1 = np.zeros(hidden)
        self.w2 = rng.normal(0, np.sqrt(1 / hidden), (hidden, outputs))
        self.b2 = np.zeros(outputs)

    @property
    def params(self):
        return [self.w1, self.b1, self.w2, self.b2]

    def forward(self, x):
        hidden = np.maximum(0, x @ self.w1 + self.b1)  # ReLU
        scores = hidden @ self.w2 + self.b2
        scores = scores - scores.max(axis=1, keepdims=True)
        probs = np.exp(scores)
        return hidden, probs / probs.sum(axis=1, keepdims=True)

    def loss_and_grads(self, x, y):
        """Cross-entropy loss and its gradients, derived by hand."""
        n = len(y)
        hidden, probs = self.forward(x)
        loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
        d_scores = probs.copy()
        d_scores[np.arange(n), y] -= 1
        d_scores /= n
        d_hidden = (d_scores @ self.w2.T) * (hidden > 0)
        return loss, [x.T @ d_hidden, d_hidden.sum(0),
                      hidden.T @ d_scores, d_scores.sum(0)]

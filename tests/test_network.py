import numpy as np

from network import Network


def test_gradients_match_numerical_estimate():
    net = Network(inputs=6, hidden=5, outputs=3)
    rng = np.random.default_rng(2)
    x, y = rng.random((4, 6)), np.array([0, 1, 2, 1])
    _, grads = net.loss_and_grads(x, y)
    for p, g in zip(net.params, grads):
        for i in np.ndindex(p.shape):
            old = p[i]
            p[i] = old + 1e-5
            up = net.loss_and_grads(x, y)[0]
            p[i] = old - 1e-5
            down = net.loss_and_grads(x, y)[0]
            p[i] = old
            assert abs((up - down) / 2e-5 - g[i]) < 1e-5

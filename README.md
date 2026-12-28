# Draw a digit: a neural network from scratch

A handwritten-digit recognizer built with NumPy only (no TensorFlow or PyTorch), with a web demo that runs in the browser.

- Two-layer network with hand-derived backpropagation
- Gradients verified against numerical estimates in the tests
- Mini-batch training with momentum, learning-rate decay and random shifts
- About 97.5% accuracy on 1,500 digits held out from training

## Try it
Open `index.html` in a browser and draw a number.

## Train it yourself
```bash
pip3 install numpy pytest
python3 train.py
python3 -m pytest
```

## Limitations
Your drawings differ from the training data, so expect more mistakes than the test score suggests. There is also no separate validation set.

## Data
A 10,000-image subset of MNIST, taken from the [`mnist` npm package](https://www.npmjs.com/package/mnist).

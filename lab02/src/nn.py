"""Two-hidden-layer network in NumPy: data, forward, loss and backward passes.

Layout: 64 -> W -> ReLU -> W -> ReLU -> 10 -> softmax
"""
import random
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

SEED = 42
RESULTS = Path(__file__).resolve().parents[1] / "results"
WIDTHS = [16, 64]
INIT_STD = 0.1  # N(0, 0.01): 0.01 is the variance
N_INPUTS, N_CLASSES = 64, 10


def set_seeds():
    random.seed(SEED)
    np.random.seed(SEED)


def load_data():
    """Return X_train, X_test, Y_train (one-hot), Y_test (one-hot)."""
    X, y = load_digits(return_X_y=True)
    X = X / 16.0
    Y = np.eye(N_CLASSES)[y]
    return train_test_split(X, Y, test_size=0.3, stratify=y, random_state=SEED)


def init_params(width):
    shapes = [(N_INPUTS, width), (width, width), (width, N_CLASSES)]
    params = {}
    for layer, shape in enumerate(shapes, start=1):
        params[f"W{layer}"] = np.random.normal(0.0, INIT_STD, shape)
        params[f"b{layer}"] = np.zeros(shape[1])
    return params


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def forward(params, X):
    z1 = X @ params["W1"] + params["b1"]
    h1 = np.maximum(z1, 0.0)
    z2 = h1 @ params["W2"] + params["b2"]
    h2 = np.maximum(z2, 0.0)
    z3 = h2 @ params["W3"] + params["b3"]
    probs = softmax(z3)
    return probs, (X, z1, h1, z2, h2, z3)


def cross_entropy(logits, Y):
    """Mean cross-entropy, computed from logits so that log(0) cannot occur."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return -(Y * log_probs).sum(axis=1).mean()


def loss_of(params, X, Y):
    _, cache = forward(params, X)
    return cross_entropy(cache[-1], Y)


def backward(params, cache, probs, Y):
    X, z1, h1, z2, h2, _ = cache
    grads = {}
    d3 = (probs - Y) / len(X)  # dL/dz3 for softmax + cross-entropy
    grads["W3"] = h2.T @ d3
    grads["b3"] = d3.sum(axis=0)
    d2 = (d3 @ params["W3"].T) * (z2 > 0)
    grads["W2"] = h1.T @ d2
    grads["b2"] = d2.sum(axis=0)
    d1 = (d2 @ params["W2"].T) * (z1 > 0)
    grads["W1"] = X.T @ d1
    grads["b1"] = d1.sum(axis=0)
    return grads


def accuracy(params, X, Y):
    probs, _ = forward(params, X)
    return (probs.argmax(axis=1) == Y.argmax(axis=1)).mean()

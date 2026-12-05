"""A scalar reverse-mode automatic differentiation engine."""
import math


class Value:
    """One node of the computation graph.

    data      the result of the forward computation
    grad      d(output)/d(this node), filled in by backward()
    parents   the nodes this one was computed from
    _backward the local derivative rule: adds this node's contribution to the
              gradients of its parents
    """

    def __init__(self, data, parents=(), op=""):
        self.data = float(data)
        self.grad = 0.0
        self.parents = parents
        self.op = op
        self._backward = lambda: None

    def __repr__(self):
        return f"Value(data={self.data:.6g}, grad={self.grad:.6g}, op={self.op!r})"

    @staticmethod
    def _wrap(x):
        return x if isinstance(x, Value) else Value(x)

    def __add__(self, other):
        other = self._wrap(other)
        out = Value(self.data + other.data, (self, other), "+")

        def rule():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = rule
        return out

    def __mul__(self, other):
        other = self._wrap(other)
        out = Value(self.data * other.data, (self, other), "*")

        def rule():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = rule
        return out

    def __pow__(self, exponent):
        assert isinstance(exponent, (int, float)), "only constant exponents"
        out = Value(self.data ** exponent, (self,), f"**{exponent}")

        def rule():
            self.grad += exponent * self.data ** (exponent - 1) * out.grad
        out._backward = rule
        return out

    def relu(self):
        out = Value(max(self.data, 0.0), (self,), "relu")

        def rule():
            self.grad += (self.data > 0) * out.grad
        out._backward = rule
        return out

    # Needed for the sigmoid output and the BCE loss of the moons model.
    def sigmoid(self):
        s = 1.0 / (1.0 + math.exp(-self.data))
        out = Value(s, (self,), "sigmoid")

        def rule():
            self.grad += s * (1.0 - s) * out.grad
        out._backward = rule
        return out

    def log(self):
        out = Value(math.log(self.data), (self,), "log")

        def rule():
            self.grad += out.grad / self.data
        out._backward = rule
        return out

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-self._wrap(other))

    def __rsub__(self, other):
        return self._wrap(other) - self

    __radd__ = __add__
    __rmul__ = __mul__

    def topological_order(self):
        """All nodes below this one, parents before children.

        Iterative, because a loss summed over many samples is a graph deeper
        than Python's recursion limit.
        """
        order, seen = [], set()
        stack = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
            elif node not in seen:
                seen.add(node)
                stack.append((node, True))
                stack.extend((p, False) for p in node.parents if p not in seen)
        return order

    def backward(self):
        """Fill in gradients. Leaf gradients accumulate across calls."""
        order = self.topological_order()
        # Intermediate nodes belong to one pass only; leaves keep accumulating.
        for node in order:
            if node.parents:
                node.grad = 0.0
        self.grad = 1.0
        for node in reversed(order):
            node._backward()


def total(values):
    """Sum of a list of Values."""
    out = values[0]
    for value in values[1:]:
        out = out + value
    return out

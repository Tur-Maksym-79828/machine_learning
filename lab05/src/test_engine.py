"""Tests for the autograd engine."""
import torch

from engine import Value, total


def test_gradient_accumulates_when_a_node_is_used_twice():
    x = Value(3.0)
    (x * x + x).backward()
    assert x.grad == 7.0  # 2x + 1


def test_leaf_gradients_accumulate_across_backward_calls():
    x = Value(2.0)
    y = x * 5.0
    y.backward()
    y.backward()
    assert x.grad == 10.0


def test_relu_blocks_negative_inputs():
    x = Value(-2.0)
    x.relu().backward()
    assert x.grad == 0.0


def test_mixed_expression_matches_pytorch():
    def expression(a, b):
        shared = a * b + b ** 3
        return (shared.relu() + (a - b).sigmoid() + (a * a + 1.0).log()) * shared

    a, b = Value(1.3), Value(-0.7)
    expression(a, b).backward()
    ta = torch.tensor(1.3, dtype=torch.float64, requires_grad=True)
    tb = torch.tensor(-0.7, dtype=torch.float64, requires_grad=True)
    expression(ta, tb).backward()
    assert abs(a.grad - ta.grad.item()) < 1e-12
    assert abs(b.grad - tb.grad.item()) < 1e-12


def test_deep_graph_does_not_hit_recursion_limit():
    values = [Value(1.0) for _ in range(5000)]
    total(values).backward()
    assert values[0].grad == 1.0

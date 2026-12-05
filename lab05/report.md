# Lab 5: Frameworks and automatic differentiation

## 1. Goal

Write a small scalar automatic-differentiation engine, check it against PyTorch, and measure what a framework gains from vectorised kernels, traced execution and contiguous memory.

## 2. Method

**Engine (`src/engine.py`).** Each `Value` node stores its data, its gradient, its parent nodes and a local derivative rule. Every operation creates a new node during the forward pass, so the computation graph is built as the code runs.

| Operation | Local derivative rule (g is the gradient of the output) |
|---|---|
| a + b | a gets g, b gets g |
| a · b | a gets b·g, b gets a·g |
| aⁿ | a gets n·aⁿ⁻¹·g |
| ReLU(a) | a gets g if a > 0, otherwise 0 |
| sigmoid(a) | a gets s·(1 − s)·g, where s is the output |
| log(a) | a gets g / a |

The first four are required; sigmoid and log were added for the loss of the moons model.

**Backward pass.** The graph is sorted topologically, the output gradient is set to 1, and the nodes are visited in reverse order. Every rule adds to the parent's gradient, so a value that is used twice receives both contributions. Leaf gradients also accumulate over repeated calls. The sort is iterative, because the summed loss gives a graph deeper than Python's recursion limit.

**Gradient check.** ((a·b + c)²).relu().sum() with 5 random values each of a, b and c, in float64. The engine is compared with PyTorch autograd and with central differences (step 1e-6). Because the square is never negative, ReLU passes everything through in this expression; its blocking behaviour is covered by a separate test. `src/test_engine.py` has 5 tests (accumulation, ReLU, a mixed expression against PyTorch, a deep graph).

**Two moons.** `make_moons(n_samples=1000, noise=0.1, random_state=42)`, stratified 70/30 split. Model 2 → 8 → 1 with ReLU in the hidden layer (the assignment names no hidden activation), sigmoid output, binary cross-entropy. Full-batch gradient descent, 100 steps, learning rate 1.0, the same initial weights in both implementations. Time: one warm-up, median of 5 runs.

**Execution modes.** A tiny model (2-8-1) and a wider one (256-512-512-10), batch sizes 1 and 1024, inference mode. Each measurement is a median of 100 calls after 20 warm-up calls. The modes were measured in 7 interleaved rounds, and the table gives the median of the rounds.

**Contiguity.** 2000×2000 float32 tensors. Each non-contiguous view is compared with a contiguous copy of the same values (7 rounds of 20 calls).

**Hardware.** Intel Core i5-12450HX, CPU only, PyTorch 2.3.1, 8 threads.

## 3. Results

### Gradient check

| Comparison | Largest absolute difference | Limit |
|---|---|---|
| Engine against PyTorch | 0 | < 1e-6 |
| Engine against numerical | 2.3e-9 | < 1e-6 |
| PyTorch against numerical | 2.3e-9 | < 1e-6 |

Both give the output 17.2735. All 5 tests pass.

### Two moons

| Implementation | Training time, 100 steps | Per step | Final loss | Train accuracy | Test accuracy |
|---|---|---|---|---|---|
| Scalar engine | 105.6 s | 1056 ms | 0.1537 | 0.9343 | 0.9533 |
| PyTorch | 0.118 s | 1.18 ms | 0.1537 | 0.9343 | 0.9533 |

The two follow the same path: the losses differ by at most 6e-16 at any step and the final weights by at most 9e-16. PyTorch is about **890 times faster**.

The reason is the unit of work. The engine creates a Python object and a Python function for every scalar operation, for each of the 700 samples, in every step. PyTorch records a handful of nodes for the whole batch and runs the arithmetic in compiled kernels.

### The graph in PyTorch

In eager mode the autograd graph of the tiny model, from output to input, is: sigmoid → linear layer (`Addmm`) → ReLU → linear layer (`Addmm`), with gradient accumulators for the weights and biases. The traced graph lists the same forward operations (`linear`, `relu`, `linear`, `sigmoid`) with fixed tensor types and shapes. Both are saved in `results/graphs.txt`.

### Eager against traced execution

**`torch.compile` did not work on this machine** (Windows). It raised no error, but a test backend that counts the graphs it receives was never called, so the code simply ran eagerly. As the assignment allows, `torch.jit.trace` is used instead, with and without freezing.

| Model | Batch | Eager (µs) | Traced (µs) | Traced and frozen (µs) | Best speed-up |
|---|---|---|---|---|---|
| 2-8-1 | 1 | 62.8 | 49.5 | 44.0 | 1.43× |
| 2-8-1 | 1024 | 118.1 | 105.0 | 95.0 | 1.24× |
| 256-512-512-10 | 1 | 351 | 308 | 288 | 1.22× |
| 256-512-512-10 | 1024 | 12 441 | 12 117 | 11 776 | 1.06× |

The table shows the last run (`results/execution_modes.csv`, with minimum and maximum over the rounds). A second run gave speed-ups within about 0.05 of these. Absolute times on this laptop can vary much more between sessions: an earlier, unrepeated measurement of the same tiny model gave 18 µs.

**When compilation helps.** Tracing removes work done by Python and by the dispatcher around each operation. That cost is roughly fixed per call, so it matters when the arithmetic is small: tiny models and single samples. With the wide model and 1024 samples, nearly all the time is spent inside matrix multiplication, which is the same compiled kernel in every mode, and the gain almost disappears. The ranges of the rounds overlap there, so a 1.06× gain is not a reliable difference. Tracing also records only one path through the code, so a model with data-dependent branches needs scripting instead.

### Tensor layout

| Tensor (2000×2000, float32) | Strides | Contiguous |
|---|---|---|
| base | (2000, 1) | yes |
| transpose | (1, 2000) | no |
| every 2nd column of a 2000×4000 tensor | (4000, 2) | no |

A view changes only shape and strides, not the data in memory. Calling `view(-1)` on the transposed tensor fails, because its elements are not in order in memory.

Time on the view divided by time on a contiguous copy:

| Operation | Transpose | Every 2nd column |
|---|---|---|
| sum of all elements | 1.00 | 1.57 |
| add 1 | 0.99 | 1.63 |
| ReLU | 1.08 | 1.44 |
| sum along dim 1 | 1.56 | 1.51 |
| matrix multiplication | 0.98 | 1.02 |
| `reshape(-1)` | about 2400 (13 ms against 0.005 ms) | 1.31 |

- **Transpose:** element-wise operations cost the same, since the data is still one dense block and PyTorch can walk it in memory order. Summing along one dimension is slower. `reshape` must copy everything (about as long as `.contiguous()`, 11–14 ms).
- **Every 2nd column:** the data has gaps, so memory is read less efficiently and simple operations are about 1.5 times slower. A copy with `.contiguous()` costs 2.5–3 ms.
- **Matrix multiplication** shows no clear difference for either view; its own cost (about 200 ms) is far larger than any layout effect.

## 4. Conclusions

1. Automatic differentiation is simple in principle: a graph, a local rule for each operation, and a reverse topological walk. An engine of about a hundred lines reproduces PyTorch's gradients exactly.
2. The value of a framework is mostly in execution. The same mathematics ran about 890 times slower with one Python object per scalar.
3. Optimisations should be measured on the target machine. `torch.compile` silently did nothing here, tracing helped only where overhead dominates, and non-contiguity ranged from free to very expensive depending on the operation.

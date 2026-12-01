# Lab 2: network design and gradient derivation

## 1. Design

```
x (64) -> [W1, b1] -> z1 (W) -> ReLU -> h1 (W)
       -> [W2, b2] -> z2 (W) -> ReLU -> h2 (W)
       -> [W3, b3] -> z3 (10) -> softmax -> p (10) -> cross-entropy with y
```

B is the batch size. Each row of a matrix is one sample.

| Quantity | Shape |
|---|---|
| X | (B, 64) |
| W1, b1 | (64, W), (W,) |
| z1, h1 | (B, W) |
| W2, b2 | (W, W), (W,) |
| z2, h2 | (B, W) |
| W3, b3 | (W, 10), (10,) |
| z3, p, y | (B, 10) |

Number of parameters:

$$N = (64W + W) + (W^2 + W) + (10W + 10) = W^2 + 76W + 10$$

This gives N = 1482 for W = 16 and N = 8970 for W = 64.

## 2. Forward pass

$$z_1 = X W_1 + b_1, \quad h_1 = \max(0, z_1)$$

$$z_2 = h_1 W_2 + b_2, \quad h_2 = \max(0, z_2)$$

$$z_3 = h_2 W_3 + b_3$$

$$p_{ik} = \frac{e^{z_{3,ik}}}{\sum_{m=1}^{10} e^{z_{3,im}}}$$

$$L = -\frac{1}{B} \sum_{i=1}^{B} \sum_{k=1}^{10} y_{ik} \log p_{ik}$$

**Expected untrained loss.** With small weights all logits are close to zero, so every class gets a probability of about 1/10 and L ≈ −log(1/10) = ln 10 = 2.3026.

## 3. Backward pass

Define the error of layer l as the derivative of the loss with respect to its pre-activation:

$$\delta_l = \frac{\partial L}{\partial z_l}$$

### 3.1 Softmax with cross-entropy

Take one sample and drop the index i. Its loss is

$$\ell = -\sum_k y_k \log p_k, \qquad \log p_k = z_k - \log \sum_m e^{z_m}$$

Here z means z3. Differentiate the logarithm of the probability with respect to one logit. The symbol 1[k = j] is 1 when k = j and 0 otherwise.

$$\frac{\partial \log p_k}{\partial z_j} = 1[k = j] - \frac{e^{z_j}}{\sum_m e^{z_m}} = 1[k = j] - p_j$$

Insert this into the loss and use that the labels of one sample sum to 1:

$$\frac{\partial \ell}{\partial z_j} = -\sum_k y_k \left( 1[k = j] - p_j \right) = -y_j + p_j \sum_k y_k = p_j - y_j$$

The batch loss is the mean over B samples, therefore

$$\delta_3 = \frac{1}{B} (p - y)$$

### 3.2 Output layer weights

Element by element:

$$z_{3,ik} = \sum_{j} h_{2,ij} W_{3,jk} + b_{3,k}$$

The weight in row j, column k affects only the logits of class k. By the chain rule, summing over all samples:

$$\frac{\partial L}{\partial W_{3,jk}} = \sum_{i} \delta_{3,ik} \, h_{2,ij}, \qquad \frac{\partial L}{\partial b_{3,k}} = \sum_{i} \delta_{3,ik}$$

In matrix form:

$$\frac{\partial L}{\partial W_3} = h_2^{T} \delta_3, \qquad \frac{\partial L}{\partial b_3} = \sum_{i} \delta_{3,i}$$

### 3.3 Second hidden layer

The activation h2 in column j affects all 10 logits of the same sample:

$$\frac{\partial L}{\partial h_{2,ij}} = \sum_{k} \delta_{3,ik} \, W_{3,jk}$$

ReLU acts on each element separately. Its derivative is 1 for a positive input and 0 for a negative one. At exactly zero it is not defined, and 0 is used.

$$\delta_{2,ij} = \frac{\partial L}{\partial h_{2,ij}} \cdot 1[z_{2,ij} > 0]$$

In matrix form, where ⊙ is the element-wise product:

$$\delta_2 = (\delta_3 W_3^{T}) \odot 1[z_2 > 0]$$

The weight gradients follow the same pattern as in 3.2:

$$\frac{\partial L}{\partial W_2} = h_1^{T} \delta_2, \qquad \frac{\partial L}{\partial b_2} = \sum_{i} \delta_{2,i}$$

### 3.4 First hidden layer

The same two steps, one layer lower:

$$\delta_1 = (\delta_2 W_2^{T}) \odot 1[z_1 > 0]$$

$$\frac{\partial L}{\partial W_1} = X^{T} \delta_1, \qquad \frac{\partial L}{\partial b_1} = \sum_{i} \delta_{1,i}$$

### 3.5 Shape check

Every gradient must have the shape of its parameter.

| Gradient | Product | Shapes | Result |
|---|---|---|---|
| W3 | h2ᵀ δ3 | (W, B) · (B, 10) | (W, 10) |
| δ2 | δ3 W3ᵀ | (B, 10) · (10, W) | (B, W) |
| W2 | h1ᵀ δ2 | (W, B) · (B, W) | (W, W) |
| δ1 | δ2 W2ᵀ | (B, W) · (W, W) | (B, W) |
| W1 | Xᵀ δ1 | (64, B) · (B, W) | (64, W) |

## 4. Update rule

For every parameter θ and learning rate η, after each mini-batch:

$$\theta \leftarrow \theta - \eta \frac{\partial L}{\partial \theta}$$

## 5. Numerical check of the derivation

For a single weight w, with ε = 1e-5:

$$n = \frac{L(w + \varepsilon) - L(w - \varepsilon)}{2 \varepsilon}, \qquad \text{relative error} = \frac{\lvert a - n \rvert}{\lvert a \rvert + \lvert n \rvert}$$

Here a is the analytic gradient from section 3. The results are in [report.md](report.md) and `results/gradient_check.csv`: 10 of 10 weights pass for both widths.

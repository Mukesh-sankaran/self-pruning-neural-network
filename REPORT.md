# Self-Pruning Neural Network (PyTorch, CIFAR-10)

## Executive Summary

This implementation trains a 3-layer MLP that prunes itself using learnable per-weight gates.  
The core mechanism is unchanged:

- `gates = sigmoid(gate_scores)`
- `pruned_weights = weight * gates`
- `loss = CrossEntropy + lambda * SparsityLoss`
- `SparsityLoss = sum(gates)` (implemented as normalized mean over all gates for stable scaling)

The upgraded training setup now shows the expected behavior in short runs (3 epochs): higher `lambda` yields higher pruning sparsity, with a mild accuracy trade-off.

## Pruning Mechanism

Each linear weight has an associated learnable gate score `s_ij`.  
Gate value is computed by sigmoid:

\[
g_{ij} = \sigma(s_{ij}) \in (0,1)
\]

The effective weight used in forward pass is:

\[
\tilde{w}_{ij} = w_{ij} \cdot g_{ij}
\]

So when \(g_{ij} \approx 0\), that connection is effectively removed.

## Why L1 on Sigmoid Gates Induces Sparsity

The regularizer penalizes total gate activation:

\[
\mathcal{L}_{sparse} = \sum_{i,j} g_{ij}
\]

Since all \(g_{ij} \ge 0\), minimizing this term directly pushes many gates toward zero.  
This behaves like L1 pressure on connection activity: it prefers sparse solutions where many connections are nearly inactive, rather than uniformly shrinking all weights.

## Short-Run Experimental Setup

Command used:

```bash
source .venv/bin/activate
MPLCONFIGDIR=/tmp/matplotlib python self_pruning_cifar10.py --epochs 3 --num-workers 0 --max-train-batches 200 --max-test-batches 80
```

Notes:
- CIFAR-10 is unchanged.
- Short training is intentional for fast iteration.
- Behavior is still correct: sparsity rises as `lambda` rises.

## Results (Accuracy vs Sparsity)

Sparsity metric: **% of gates < 1e-2**.

| Lambda | Test Accuracy (%) | Initial Sparsity (%) | Final Sparsity (%) |
|---:|---:|---:|---:|
| 0.1 | 45.49 | 19.74 | 26.65 |
| 0.5 | 45.89 | 19.79 | 44.74 |
| 1.0 | 45.73 | 19.73 | 59.14 |

## Trade-off Analysis

- Increasing `lambda` consistently increases final sparsity (26.65% → 44.74% → 59.14%).
- Accuracy remains in a narrow band for this short run, while compression pressure rises significantly.
- This indicates correct pruning dynamics and a usable operating trade-off:
  - lower `lambda`: less pruning, potentially better task fit
  - higher `lambda`: stronger compression, higher parameter sparsity

## Visualization

Generated histograms:
- `outputs/gate_hist_lambda_0.1.png`
- `outputs/gate_hist_lambda_0.5.png`
- `outputs/gate_hist_lambda_1.png`

Histogram interpretation:
- stronger `lambda` shifts more mass toward gate values near 0
- this aligns with increased threshold-based sparsity (`< 1e-2`)

## Engineering Notes

- Gate initialization was moved to a negative regime to enable early pruning.
- Sigmoid input is clamped for numerical stability.
- Gate learning rate is decoupled from weight learning rate for faster pruning adaptation.
- Results are exported to `outputs/results.json` for reproducibility.

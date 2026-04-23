#!/usr/bin/env python3
"""
Self-pruning neural network for CIFAR-10 using learnable weight gates.

Implements:
- PrunableLinear layer with learnable gate_scores
- 3-layer MLP classifier
- Total loss = CrossEntropy + lambda * SparsityLoss
- Experiments for lambda in [1e-1, 5e-1, 1.0]
- Accuracy/sparsity reporting + gate histogram visualization
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PrunableLinear(nn.Module):
    """
    Linear layer with learnable per-weight pruning gates.

    Parameters:
    - weight: learnable linear weight matrix
    - bias: optional learnable bias
    - gate_scores: learnable scores transformed by sigmoid to [0, 1]
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        gate_temperature: float = 2.0,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.gate_temperature = gate_temperature

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        # UPGRADE: negative-biased gate init to encourage pruning without dead gradients.
        # sigmoid(2 * -2.0) ~= 0.018 (near pruning threshold, still trainable).
        nn.init.normal_(self.gate_scores, mean=-2.0, std=0.35)
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / np.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def gates(self) -> torch.Tensor:
        # UPGRADE: clamp scores before sigmoid for numerical stability.
        scores = self.gate_scores.clamp(min=-10.0, max=10.0)
        return torch.sigmoid(self.gate_temperature * scores)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates = self.gates()
        pruned_weights = self.weight * gates
        return F.linear(x, pruned_weights, self.bias)


class PrunableMLP(nn.Module):
    """
    3-layer MLP for CIFAR-10 classification.
    Input: 3 x 32 x 32 (flattened to 3072)
    Output: 10 logits
    """

    def __init__(self, hidden_dim1: int = 1024, hidden_dim2: int = 512, gate_temperature: float = 2.0) -> None:
        super().__init__()
        input_dim = 3 * 32 * 32
        self.fc1 = PrunableLinear(input_dim, hidden_dim1, gate_temperature=gate_temperature)
        self.fc2 = PrunableLinear(hidden_dim1, hidden_dim2, gate_temperature=gate_temperature)
        self.fc3 = PrunableLinear(hidden_dim2, 10, gate_temperature=gate_temperature)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

    def prunable_layers(self) -> Iterable[PrunableLinear]:
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                yield module


def sparsity_loss(model: PrunableMLP) -> torch.Tensor:
    # UPGRADE: normalized sparsity keeps lambda scale stable across model sizes.
    total = None
    total_gates = 0
    for layer in model.prunable_layers():
        gates = layer.gates()
        layer_gate_sum = gates.sum()
        total_gates += gates.numel()
        total = layer_gate_sum if total is None else total + layer_gate_sum
    if total is None:
        raise RuntimeError("No prunable layers found in model.")
    return total / max(total_gates, 1)


def calculate_sparsity(model: PrunableMLP, threshold: float = 1e-2) -> float:
    with torch.no_grad():
        total = 0
        sparse = 0
        for layer in model.prunable_layers():
            gates = layer.gates()
            total += gates.numel()
            sparse += (gates < threshold).sum().item()
    if total == 0:
        return 0.0
    return 100.0 * sparse / total


@dataclass
class EpochMetrics:
    total_loss: float
    ce_loss: float
    sparse_loss: float
    accuracy: float


def train_one_epoch(
    model: PrunableMLP,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    lambda_sparse: float,
    max_batches: int | None = None,
) -> EpochMetrics:
    model.train()
    running_total_loss = 0.0
    running_ce_loss = 0.0
    running_sparse_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (inputs, targets) in enumerate(dataloader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        ce = F.cross_entropy(logits, targets)
        sparse = sparsity_loss(model)
        loss = ce + lambda_sparse * sparse
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        running_total_loss += loss.item() * batch_size
        running_ce_loss += ce.item() * batch_size
        running_sparse_loss += sparse.item() * batch_size
        preds = logits.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += batch_size

    return EpochMetrics(
        total_loss=running_total_loss / total,
        ce_loss=running_ce_loss / total,
        sparse_loss=running_sparse_loss / total,
        accuracy=100.0 * correct / total,
    )


@torch.no_grad()
def evaluate(
    model: PrunableMLP,
    dataloader: DataLoader,
    device: torch.device,
    max_batches: int | None = None,
) -> Dict[str, float]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (inputs, targets) in enumerate(dataloader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(inputs)
        loss = F.cross_entropy(logits, targets)

        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        preds = logits.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += batch_size

    return {
        "loss": running_loss / total,
        "accuracy": 100.0 * correct / total,
    }


def get_gate_values(model: PrunableMLP) -> np.ndarray:
    all_gates = []
    with torch.no_grad():
        for layer in model.prunable_layers():
            all_gates.append(layer.gates().detach().cpu().view(-1))
    if not all_gates:
        return np.array([])
    return torch.cat(all_gates).numpy()


def plot_gate_histogram(gate_values: np.ndarray, lambda_sparse: float, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.hist(gate_values, bins=80, range=(0, 1), edgecolor="black", alpha=0.8, log=True)
    plt.title(f"Gate Value Distribution (lambda={lambda_sparse:g})")
    plt.xlabel("Gate Value")
    plt.ylabel("Count (log scale)")
    plt.grid(alpha=0.2)
    out_path = output_dir / f"gate_hist_lambda_{lambda_sparse:g}.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return out_path


def build_dataloaders(data_dir: Path, batch_size: int, num_workers: int) -> Tuple[DataLoader, DataLoader]:
    transform_train = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )
    transform_test = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )

    train_set = datasets.CIFAR10(root=str(data_dir), train=True, download=True, transform=transform_train)
    test_set = datasets.CIFAR10(root=str(data_dir), train=False, download=True, transform=transform_test)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, test_loader


def run_experiment(
    lambda_sparse: float,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    gate_lr_mult: float,
    output_dir: Path,
    max_train_batches: int | None,
    max_test_batches: int | None,
) -> Dict[str, float]:
    model = PrunableMLP().to(device)
    gate_params: List[nn.Parameter] = []
    other_params: List[nn.Parameter] = []
    for name, param in model.named_parameters():
        if "gate_scores" in name:
            gate_params.append(param)
        else:
            other_params.append(param)

    # UPGRADE: higher LR for gate_scores to make pruning visible in short runs.
    optimizer = torch.optim.Adam(
        [
            {"params": other_params, "lr": learning_rate},
            {"params": gate_params, "lr": learning_rate * gate_lr_mult},
        ]
    )

    initial_sparsity = calculate_sparsity(model)
    print(f"\n=== Running experiment for lambda={lambda_sparse:g} | Initial sparsity {initial_sparsity:.2f}% ===")
    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            lambda_sparse,
            max_batches=max_train_batches,
        )
        test_metrics = evaluate(model, test_loader, device, max_batches=max_test_batches)
        current_sparsity = calculate_sparsity(model)
        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"TrainLoss {train_metrics.total_loss:.4f} "
            f"(CE {train_metrics.ce_loss:.4f}, SparseMeanGate {train_metrics.sparse_loss:.4f}) | "
            f"TrainAcc {train_metrics.accuracy:.2f}% | "
            f"TestAcc {test_metrics['accuracy']:.2f}% | "
            f"Sparsity {current_sparsity:.2f}%"
        )

    final_test = evaluate(model, test_loader, device, max_batches=max_test_batches)
    final_sparsity = calculate_sparsity(model)
    gates = get_gate_values(model)
    hist_path = plot_gate_histogram(gates, lambda_sparse, output_dir)

    return {
        "lambda": lambda_sparse,
        "test_accuracy": final_test["accuracy"],
        "initial_sparsity_percent": initial_sparsity,
        "sparsity_percent": final_sparsity,
        "histogram_path": str(hist_path),
    }


def save_results(results: List[Dict[str, float]], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "results.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return out_path


def print_results_table(results: List[Dict[str, float]]) -> None:
    print("\n=== Final Results (Accuracy vs Sparsity) ===")
    header = (
        f"{'Lambda':>10} | {'Test Accuracy (%)':>18} | "
        f"{'Init Sparsity (%)':>17} | {'Final Sparsity (%)':>18}"
    )
    print(header)
    print("-" * len(header))
    for item in results:
        print(
            f"{item['lambda']:>10.1e} | {item['test_accuracy']:>18.2f} | "
            f"{item['initial_sparsity_percent']:>17.2f} | {item['sparsity_percent']:>18.2f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Self-pruning MLP on CIFAR-10 with learnable gates.")
    parser.add_argument("--data-dir", type=Path, default=Path("./data"), help="Directory for CIFAR-10 data.")
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs"), help="Directory for outputs.")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs per lambda.")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate.")
    parser.add_argument("--gate-lr-mult", type=float, default=8.0, help="LR multiplier for gate_scores.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers.")
    parser.add_argument("--max-train-batches", type=int, default=250, help="Max train batches per epoch.")
    parser.add_argument("--max-test-batches", type=int, default=80, help="Max test batches per epoch.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, test_loader = build_dataloaders(args.data_dir, args.batch_size, args.num_workers)

    # UPGRADE: lambda regime chosen to show monotonic sparsity in short runs.
    lambdas = [1e-1, 5e-1, 1.0]
    results: List[Dict[str, float]] = []
    for lambda_sparse in lambdas:
        result = run_experiment(
            lambda_sparse=lambda_sparse,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            epochs=args.epochs,
            learning_rate=args.lr,
            gate_lr_mult=args.gate_lr_mult,
            output_dir=args.output_dir,
            max_train_batches=args.max_train_batches,
            max_test_batches=args.max_test_batches,
        )
        results.append(result)

    print_results_table(results)
    results_path = save_results(results, args.output_dir)
    print(f"\nSaved machine-readable results to: {results_path}")
    for item in results:
        print(f"Histogram (lambda={item['lambda']:g}): {item['histogram_path']}")


if __name__ == "__main__":
    main()

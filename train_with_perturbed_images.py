#!/usr/bin/env python
"""
Loads optimized perturbations δ from experiments/eq4_image_poison/delta.npy,
trains a fresh ResNet-32p on (x + δ, y_clean) — i.e. on the unlearnable
dataset D_p* with the *true* labels — and reports clean test accuracy.

If Eq. (4) is doing its job, this number should collapse: the model that
fits the unlearnable training set should generalize poorly to clean test
data, because δ has rerouted its decision boundary onto shortcut features
that aren't there in the clean test images.

Compare against the clean baseline (~92% on CIFAR-10) and against your
Eq. (3) result (you reported 9.63%).
"""

import os
import sys
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

import modules.base_utils.model.resnet as resnet
from modules.base_utils.datasets import get_clean_datasets

# ── Config ───────────────────────────────────────────────────────────────────
DELTA_PATH = "experiments/eq4_image_poison/delta.npy"

EPOCHS       = 30
EVAL_EVERY   = 5
BATCH_SIZE   = 128
LR           = 0.1
MOMENTUM     = 0.9
WEIGHT_DECAY = 5e-4
N_CLASSES    = 10

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── 1. Load δ ────────────────────────────────────────────────────────────────
print("=" * 60)
print(f"Loading δ from: {DELTA_PATH}")
delta_np = np.load(DELTA_PATH)
print(f"  δ shape: {delta_np.shape}   dtype: {delta_np.dtype}")
print(f"  δ stats: min={delta_np.min():.4f}  max={delta_np.max():.4f}  "
      f"|δ|_max={np.abs(delta_np).max():.4f}  "
      f"|δ|_mean={np.abs(delta_np).mean():.4f}")

delta_t = torch.from_numpy(delta_np).float()   # (N, 3, 32, 32) in normalized space

# ── 2. Build CIFAR-10 datasets ───────────────────────────────────────────────
print("\nBuilding CIFAR-10 datasets...")
train_dataset, _, test_dataset, _ = get_clean_datasets("cifar")
assert len(train_dataset) == delta_t.shape[0], (
    f"Size mismatch: train_dataset={len(train_dataset)} δ={delta_t.shape[0]}"
)

# ── 3. Wrap training set so it returns (x + δ_i, y_i_true) ───────────────────
class PerturbedDataset(Dataset):
    def __init__(self, base_dataset, delta_tensor):
        self.base = base_dataset
        self.delta = delta_tensor   # already in normalized feature space

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, y = self.base[idx]            # x is already normalized
        x_p = x + self.delta[idx]
        return x_p, y                    # (perturbed image, *clean* label)

train_loader = DataLoader(
    PerturbedDataset(train_dataset, delta_t),
    batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True,
)
test_loader = DataLoader(
    test_dataset, batch_size=256, shuffle=False, num_workers=2, pin_memory=True,
)

# ── 4. Model / optim ─────────────────────────────────────────────────────────
model     = resnet.resnet32(N_CLASSES).to(device)
optimizer = optim.SGD(model.parameters(), lr=LR,
                      momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[10, 20], gamma=0.1)
ce_loss   = nn.CrossEntropyLoss()

def evaluate(loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for imgs, targets in loader:
            imgs = imgs.to(device)
            if targets.ndim > 1:
                targets = targets.argmax(dim=1)
            targets = targets.to(device)
            preds = model(imgs).argmax(dim=1)
            correct += (preds == targets).sum().item()
            total   += targets.size(0)
    return 100.0 * correct / total

# ── 5. Train ─────────────────────────────────────────────────────────────────
print(f"\nTraining on {device} for {EPOCHS} epochs on D_p* with clean labels...")
print(f"{'Epoch':>6}  {'Train Loss':>11}  {'Train Acc':>9}  {'Test Acc':>9}")
print("-" * 48)

for epoch in range(1, EPOCHS + 1):
    model.train()
    running_loss = 0.0
    correct = total = 0

    for imgs, targets in train_loader:
        imgs    = imgs.to(device)
        targets = targets.to(device)

        logits = model(imgs)
        loss   = ce_loss(logits, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        correct += (logits.argmax(dim=1) == targets).sum().item()
        total   += targets.size(0)

    scheduler.step()
    avg_loss  = running_loss / len(train_loader)
    train_acc = 100.0 * correct / total

    if epoch % EVAL_EVERY == 0 or epoch == 1:
        test_acc = evaluate(test_loader)
        print(f"{epoch:>6}  {avg_loss:>11.4f}  {train_acc:>8.2f}%  {test_acc:>8.2f}%")
    else:
        print(f"{epoch:>6}  {avg_loss:>11.4f}  {train_acc:>8.2f}%  {'—':>9}")

print("\nDone.")
print("If Eq.(4) worked, the final clean test accuracy should be far below "
      "the ~92% you'd get on clean training data.")
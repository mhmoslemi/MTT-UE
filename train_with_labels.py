# #!/usr/bin/env python
"""
Reads optimized soft labels from experiments/clean_attack/labels.npy,
converts them to hard labels for ALL 50,000 training examples by argmax,
saves the resulting (50000,) vector to experiments/clean_attack/all_flips.npy,
then trains a ResNet-32p on CIFAR-10 with those hard labels.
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
LABELS_PATH    = "experiments/clean_attack/labels.npy"
TRUE_PATH      = "experiments/clean_attack/true.npy"
ALL_FLIPS_PATH = "experiments/clean_attack/all_flips.npy"

EPOCHS       = 30
EVAL_EVERY   = 5
BATCH_SIZE   = 128
LR           = 0.1
MOMENTUM     = 0.9
WEIGHT_DECAY = 5e-4
N_CLASSES    = 10
PRINT_HEAD   = 5

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── 1. Load soft labels and reduce to hard labels by argmax ──────────────────
print("=" * 60)
print(f"Loading soft labels: {LABELS_PATH}")
labels_np = np.load(LABELS_PATH)
true_np   = np.load(TRUE_PATH)
print(f"  labels shape: {labels_np.shape}   dtype: {labels_np.dtype}")
print(f"  true   shape: {true_np.shape}     dtype: {true_np.dtype}")

# Hard labels for ALL training examples — no budget, no margin filtering.
hard_labels = labels_np.argmax(axis=1).astype(np.int64)   # shape (50000,)
true_labels = true_np.argmax(axis=1).astype(np.int64)     # shape (50000,)

n_disagree = int((hard_labels != true_labels).sum())
print(f"  Examples where optimized label != true: {n_disagree}/{len(hard_labels)} "
      f"({100 * n_disagree / len(hard_labels):.1f}%)")

print(f"  Head ({PRINT_HEAD} rows):")
for i in range(PRINT_HEAD):
    flag = "FLIP" if hard_labels[i] != true_labels[i] else "    "
    print(f"    [{i}] true={true_labels[i]}  optimized={hard_labels[i]}  {flag}  "
          f"soft={np.round(labels_np[i], 3)}")

# Save the all-flips label vector so it can be reused later.
np.save(ALL_FLIPS_PATH, hard_labels)
print(f"  Saved hard labels to: {ALL_FLIPS_PATH}  shape={hard_labels.shape}")
print("=" * 60)

# ── 2. Build CIFAR-10 datasets ───────────────────────────────────────────────
print("\nBuilding CIFAR-10 datasets...")
train_dataset, _, test_dataset, _ = get_clean_datasets("cifar")

# ── 3. Wrap training set with the hard labels from all_flips.npy ─────────────
class HardLabelDataset(Dataset):
    def __init__(self, base_dataset, hard_labels):
        assert len(base_dataset) == len(hard_labels), \
            f"size mismatch: dataset={len(base_dataset)} labels={len(hard_labels)}"
        self.base = base_dataset
        self.labels = torch.from_numpy(hard_labels).long()

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        img, _ = self.base[idx]   # discard the original integer label
        return img, self.labels[idx]

train_loader = DataLoader(
    HardLabelDataset(train_dataset, hard_labels),
    batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True,
)
test_loader = DataLoader(
    test_dataset, batch_size=256, shuffle=False, num_workers=2, pin_memory=True,
)

# ── 4. Model, optimizer, scheduler ───────────────────────────────────────────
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

# ── 5. Training loop ─────────────────────────────────────────────────────────
print(f"\nTraining on {device} for {EPOCHS} epochs with hard all-flip labels...")
print(f"{'Epoch':>6}  {'Train Loss':>11}  {'Test Acc':>9}")
print("-" * 35)

for epoch in range(1, EPOCHS + 1):
    model.train()
    running_loss = 0.0
    n_batches    = 0

    for imgs, hard_targets in train_loader:
        imgs         = imgs.to(device)
        hard_targets = hard_targets.to(device)

        logits = model(imgs)
        loss   = ce_loss(logits, hard_targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        n_batches    += 1

    scheduler.step()
    avg_loss = running_loss / n_batches

    if epoch % EVAL_EVERY == 0 or epoch == 1:
        test_acc = evaluate(test_loader)
        print(f"{epoch:>6}  {avg_loss:>11.4f}  {test_acc:>8.2f}%")
    else:
        print(f"{epoch:>6}  {avg_loss:>11.4f}  {'—':>9}")

print("\nDone.")
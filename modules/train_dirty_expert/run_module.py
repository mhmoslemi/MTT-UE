"""
Trains an *expert* model on (clean images, dirty labels y_p*) — the labels
optimized in Eq. (3) — and saves its weight + optimizer trajectory.

This trajectory is what generate_images/ will match: a student trained on
(x + δ, y_clean) whose weights end up at the same point as this expert is,
by definition, a model that maps clean inputs to dirty labels.
"""

from pathlib import Path
import sys

import torch
import numpy as np

from modules.train_expert.utils import checkpoint_callback
from modules.base_utils.datasets import (
    get_clean_datasets, get_n_classes, LabelWrappedDataset,
)
from modules.base_utils.util import (
    extract_toml, load_model, clf_eval, mini_train,
    get_train_info, needs_big_ims, slurmify_path,
)


def run(experiment_name, module_name, **kwargs):
    slurm_id = kwargs.get('slurm_id', None)
    args = extract_toml(experiment_name, module_name)

    model_flag = args["model"]
    dataset_flag = args["dataset"]
    train_flag = args["trainer"]
    dirty_labels_path = args["dirty_labels"]
    ckpt_iters = args.get("checkpoint_iters")
    train_pct = args.get("train_pct", 1.0)
    batch_size = args.get("batch_size", None)
    epochs = args.get("epochs", None)
    optim_kwargs = args.get("optim_kwargs", {})
    scheduler_kwargs = args.get("scheduler_kwargs", {})
    output_dir = slurmify_path(args["output_dir"], slurm_id)

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    if slurm_id is None:
        slurm_id = "{}"

    print("Building datasets...")
    big_ims = needs_big_ims(model_flag)
    train_clean, _, test_set, _ = get_clean_datasets(
        dataset_flag, train_pct=train_pct, big=big_ims
    )

    print(f"Loading dirty labels from {dirty_labels_path} ...")
    y_dirty_np = np.load(dirty_labels_path)
    y_dirty = torch.tensor(y_dirty_np)
    if y_dirty.ndim > 1:
        y_dirty = y_dirty.argmax(dim=1)
    y_dirty = y_dirty.long()
    print(f"  y_dirty shape: {tuple(y_dirty.shape)}  "
          f"unique: {len(torch.unique(y_dirty))}")

    train_dirty = LabelWrappedDataset(train_clean, y_dirty)

    print("Training dirty expert on (clean_x, y_p*)...")
    n_classes = get_n_classes(dataset_flag)
    model = load_model(model_flag, n_classes)
    batch_size, epochs, opt, lr_scheduler = get_train_info(
        model.parameters(), train_flag,
        batch_size=batch_size, epochs=epochs,
        optim_kwargs=optim_kwargs, scheduler_kwargs=scheduler_kwargs,
    )

    mini_train(
        model=model,
        train_data=train_dirty,
        test_data=[test_set],
        batch_size=batch_size,
        opt=opt,
        scheduler=lr_scheduler,
        epochs=epochs,
        callback=lambda m, o, e, i: checkpoint_callback(
            m, o, e, i, ckpt_iters, output_dir
        ),
    )

    print("Evaluating dirty expert on clean test set...")
    test_acc = clf_eval(model, test_set)[0]
    print(f"  clean test acc: {test_acc * 100:.2f}%   "
          "(low is expected — this expert is supposed to be useless on clean data)")


if __name__ == "__main__":
    experiment_name, module_name = sys.argv[1], sys.argv[2]
    run(experiment_name, module_name)
"""
Solves Eq. (4) via canonical MTT trajectory matching against a pre-trained
dirty expert (see modules/train_dirty_expert/).

For each iteration i:
  - load checkpoint θ_k from the dirty-expert trajectory into BOTH expert and
    student models, and load the expert optimizer state at θ_k
  - take ONE real expert SGD step on (x_clean, y_p*)        → θ_{k+1}
  - take ONE differentiable student SGD step on (x + δ, y_clean) → φ_{k+1}
    (gradients flow through δ via autograd.grad with create_graph=True)
  - loss = ||φ_{k+1} - θ_{k+1}||² / ||θ_k - θ_{k+1}||²        (FLIP's normalized MSE)
  - backprop into δ, project δ onto per-channel L_∞ ε-ball

The structure mirrors the trajectory-matching block in FLIP's original
generate_labels/run_module.py one-for-one. The only swaps: (a) the
optimizable variable is δ (per-example image perturbation) instead of
labels_syn, (b) the expert is trained on (x, y_p*), (c) the student
forward pass uses (x + δ, y_clean) instead of (x, y_p).
"""

from pathlib import Path
import sys

import torch
import numpy as np

from modules.base_utils.datasets import (
    get_clean_datasets, get_n_classes, CIFAR_TRANSFORM_NORMALIZE_STD,
)
from modules.base_utils.util import (
    extract_toml, get_module_device, load_model,
    either_dataloader_dataset_to_both, make_pbar,
    needs_big_ims, slurmify_path, clf_loss, total_mse_distance,
)
from modules.generate_labels.utils import (
    coalesce_attack_config, extract_experts, sgd_step,
)


def _per_channel_eps(dataset_flag, epsilon, device):
    """Translate pixel-space L_∞ radius into per-channel bounds in the
    *normalized* feature space the dataloader actually returns."""
    if dataset_flag in ("cifar", "cifar_100"):
        std = torch.tensor(CIFAR_TRANSFORM_NORMALIZE_STD)
    else:
        std = torch.tensor((0.229, 0.224, 0.225))
    return (epsilon / std).view(1, 3, 1, 1).to(device)


def run(experiment_name, module_name, **kwargs):
    slurm_id = kwargs.get('slurm_id', None)
    args = extract_toml(experiment_name, module_name)

    input_pths = args["input_pths"]
    opt_pths = args["opt_pths"]
    expert_model_flag = args["expert_model"]
    dataset_flag = args["dataset"]
    dirty_labels_path = args["dirty_labels"]
    epsilon = args.get("epsilon", 8.0 / 255.0)
    delta_lr = args.get("delta_lr", 0.05)
    delta_momentum = args.get("delta_momentum", 0.9)
    train_pct = args.get("train_pct", 1.0)
    batch_size = args.get("batch_size", 256)
    expert_config = args.get('expert_config', {})
    config = coalesce_attack_config(args.get("attack_config", {}))

    output_dir = slurmify_path(args["output_dir"], slurm_id)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    print("Building datasets...")
    big_ims = needs_big_ims(expert_model_flag)
    n_classes = get_n_classes(dataset_flag)
    _, _, _, mtt_dataset = get_clean_datasets(
        dataset_flag, train_pct=train_pct, big=big_ims
    )

    expert_model = load_model(expert_model_flag, n_classes)
    student_model = load_model(expert_model_flag, n_classes)
    device = get_module_device(student_model)

    eps_norm = _per_channel_eps(dataset_flag, epsilon, device)

    # ----------------------------- δ init -----------------------------
    n_train = len(mtt_dataset)
    sample_x = mtt_dataset[0][0]
    C, H, W = sample_x.shape
    delta = (torch.rand(n_train, C, H, W, device=device) * 2 - 1) * eps_norm * 0.5
    delta = delta.detach().requires_grad_(True)
    print(f"  δ shape: {tuple(delta.shape)}  ε(pixel)={epsilon:.4f}  "
          f"ε(norm,max)={eps_norm.max().item():.4f}")

    # ------------------------- y_p* (Eq.3 result) ---------------------
    print(f"Loading dirty labels {dirty_labels_path} ...")
    y_dirty_np = np.load(dirty_labels_path)
    y_dirty = torch.tensor(y_dirty_np)
    if y_dirty.ndim > 1:
        y_dirty = y_dirty.argmax(dim=1)
    y_p_star = y_dirty.long().to(device)

    # ----------------------- dirty-expert trajectory ------------------
    print("Loading dirty-expert trajectory checkpoints...")
    expert_starts, expert_opt_starts = extract_experts(
        expert_config, input_pths, config['iterations'],
        expert_opt_path=opt_pths,
    )

    # ----------------------------- optimizers --------------------------
    optimizer_expert = torch.optim.SGD(
        expert_model.parameters(), **config['expert_kwargs']
    )
    optimizer_delta = torch.optim.SGD(
        [delta], lr=delta_lr, momentum=delta_momentum,
    )

    mtt_dataloader, _ = either_dataloader_dataset_to_both(
        mtt_dataset, batch_size=batch_size,
    )

    print("Optimizing perturbations via MTT trajectory matching...")
    losses = []
    with make_pbar(total=config['iterations'] * len(mtt_dataset)) as pbar:
        for i in range(config['iterations']):
            for _x_t, _y_t, x_d, y_true_oh, idx in mtt_dataloader:
                x_d = x_d.to(device)
                y_true_oh = y_true_oh.to(device)
                y_clean = y_true_oh.argmax(dim=1)
                y_target = y_p_star[idx]

                delta_batch = delta[idx]
                x_perturbed = x_d + delta_batch

                # ---- Load θ_k into both models ----
                checkpoint = torch.load(expert_starts[i])
                expert_model.load_state_dict(checkpoint)
                student_model.load_state_dict(
                    {k: v.clone() for k, v in checkpoint.items()}
                )
                expert_start_params = [
                    v.clone().detach() for v in expert_model.parameters()
                ]

                # Load expert optimizer state at θ_k
                optimizer_expert.load_state_dict(torch.load(expert_opt_starts[i]))
                state_dict = torch.load(expert_opt_starts[i])

                # ---- Expert: one real SGD step on (x_clean, y_p*) → θ_{k+1} ----
                expert_model.train()
                expert_model.zero_grad()
                expert_loss = clf_loss(expert_model(x_d), y_target)
                expert_loss.backward()
                optimizer_expert.step()
                expert_model.eval()

                # ---- Student: one differentiable SGD step on (x+δ, y_clean) ----
                student_model.train()
                student_model.zero_grad()
                student_loss = clf_loss(student_model(x_perturbed), y_clean)
                grads = torch.autograd.grad(
                    student_loss, student_model.parameters(),
                    create_graph=True,
                )

                opt_params = state_dict['param_groups'][0]
                opt_states = list(state_dict['state'].values())

                # Accumulate ||φ_{k+1} - θ_{k+1}||²  and  ||θ_k - θ_{k+1}||²
                param_loss = torch.tensor(0.0, device=device)
                param_dist = torch.tensor(0.0, device=device)

                for initial, student, expert, grad, state in zip(
                    expert_start_params,
                    student_model.parameters(),
                    expert_model.parameters(),
                    grads,
                    opt_states,
                ):
                    student_update = sgd_step(student, grad, state, opt_params)
                    expert_post = expert.detach()
                    param_loss = param_loss + total_mse_distance(student_update, expert_post)
                    param_dist = param_dist + total_mse_distance(initial, expert_post)

                # Normalized — denominator is a non-differentiable scalar
                grand_loss = param_loss / (param_dist.detach() + 1e-12)

                optimizer_delta.zero_grad()
                grand_loss.backward()
                optimizer_delta.step()

                # Project δ onto the per-channel L_∞ ε-ball
                with torch.no_grad():
                    delta.data = torch.maximum(
                        torch.minimum(delta.data, eps_norm),
                        -eps_norm,
                    )

                losses.append(grand_loss.item())
                pbar.update(len(idx))
                pbar.set_postfix(**{
                    'gloss': "%.4g" % grand_loss.item(),
                    'avg20': "%.4g" % np.mean(losses[-20:]),
                    'δmax': "%.3g" % delta.detach().abs().max().item(),
                })

    print("Saving results...")
    np.save(output_dir + "delta.npy", delta.detach().cpu().numpy())
    np.save(output_dir + "losses.npy", np.array(losses))
    print(f"  δ saved to {output_dir}delta.npy")


if __name__ == "__main__":
    experiment_name, module_name = sys.argv[1], sys.argv[2]
    run(experiment_name, module_name)
"""Memory-bounded PPO update with exact logical-batch gradient accumulation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn


@dataclass
class AccumulatedUpdateResult:
    updated: bool
    pg_loss: float
    v_loss: float
    entropy: float
    old_approx_kl: float
    approx_kl: float
    clipfrac: float
    explained_var: float


def accumulated_ppo_update(
    *,
    agent: nn.Module,
    optimizer: torch.optim.Optimizer,
    data: Any,
    args: Any,
    device: torch.device,
    chunk_size: int,
    task_id: torch.Tensor | None,
    evaluate_fn: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
) -> AccumulatedUpdateResult:
    """Accumulate microbatch gradients while preserving full-batch loss denominators."""

    batch_size = int(data.qpos.shape[0])
    microbatch_size = min(int(args.train_microbatch_size), batch_size)
    advantages = data.advantages.float()
    if args.norm_adv:
        advantages = (advantages - advantages.mean()) / (
            advantages.std(unbiased=False) + 1e-8
        )

    # Every valid chunk element contributes equally, exactly as in the old full-batch loss.
    action_dim = int(data.actions.shape[-1])
    total_valid = (
        data.executed_len.clamp(min=0, max=chunk_size).sum().item() * action_dim
    )
    total_valid = max(float(total_valid), 1.0)

    pg_sum = 0.0
    entropy_sum = 0.0
    old_kl_sum = 0.0
    kl_sum = 0.0
    clip_sum = 0.0
    value_loss_sum = 0.0
    optimizer.zero_grad(set_to_none=True)

    for start in range(0, batch_size, microbatch_size):
        stop = min(start + microbatch_size, batch_size)
        qpos = data.qpos[start:stop].to(device, non_blocking=True)
        images = data.images[start:stop].to(device, non_blocking=True).float().div_(255.0)
        actions = data.actions[start:stop].to(device, non_blocking=True)
        old_logprobs = data.old_logprobs[start:stop].to(device, non_blocking=True)
        returns = data.returns[start:stop].to(device, non_blocking=True)
        old_values = data.old_values[start:stop].to(device, non_blocking=True)
        executed_len = data.executed_len[start:stop].to(device, non_blocking=True)
        mb_advantages = advantages[start:stop].to(device, non_blocking=True)
        task_mb = None if task_id is None else task_id.expand(stop - start)

        _, newlogprob_elem, entropy_elem, newvalue = evaluate_fn(
            agent,
            qpos,
            images,
            action=actions,
            action_horizon=chunk_size,
            task_id=task_mb,
            temperature=args.discrete_temperature,
        )
        logratio = newlogprob_elem - old_logprobs
        ratio = logratio.exp()
        step_idx = torch.arange(chunk_size, device=device).view(1, -1, 1)
        mask = (step_idx < executed_len.view(-1, 1, 1)).to(dtype=ratio.dtype)
        mask = mask.expand_as(ratio)

        adv = mb_advantages.unsqueeze(1).unsqueeze(2)
        pg_loss1 = -adv * ratio
        pg_loss2 = -adv * torch.clamp(
            ratio, 1 - args.clip_coef, 1 + args.clip_coef
        )
        pg_numerator = (torch.max(pg_loss1, pg_loss2) * mask).sum()
        entropy_numerator = (entropy_elem * mask).sum()

        newvalue = newvalue.view(-1)
        if args.clip_vloss:
            v_loss_unclipped = (newvalue - returns) ** 2
            v_clipped = old_values + torch.clamp(
                newvalue - old_values, -args.clip_coef, args.clip_coef
            )
            value_numerator = torch.max(v_loss_unclipped, v_clipped).sum()
        else:
            value_numerator = ((newvalue - returns) ** 2).sum()

        loss = (
            pg_numerator / total_valid
            - args.ent_coef * entropy_numerator / total_valid
            + args.vf_coef * 0.5 * value_numerator / batch_size
        )
        loss.backward()

        with torch.no_grad():
            pg_sum += float(pg_numerator.item())
            entropy_sum += float(entropy_numerator.item())
            value_loss_sum += float(value_numerator.item())
            old_kl_sum += float(((-logratio) * mask).sum().item())
            kl_sum += float((((ratio - 1) - logratio) * mask).sum().item())
            clip_sum += float(
                (((ratio - 1.0).abs() > args.clip_coef).float() * mask).sum().item()
            )

        del qpos, images, actions, old_logprobs, returns, old_values
        del executed_len, mb_advantages, newlogprob_elem, entropy_elem, newvalue
        del logratio, ratio, mask, loss

    approx_kl = kl_sum / total_valid
    updated = not (
        args.target_kl is not None and approx_kl > float(args.target_kl)
    )
    if updated:
        nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
        optimizer.step()
    else:
        optimizer.zero_grad(set_to_none=True)

    y_pred = data.old_values.detach().cpu().numpy()
    y_true = data.returns.detach().cpu().numpy()
    var_y = np.var(y_true)
    explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y
    return AccumulatedUpdateResult(
        updated=updated,
        pg_loss=pg_sum / total_valid,
        v_loss=0.5 * value_loss_sum / batch_size,
        entropy=entropy_sum / total_valid,
        old_approx_kl=old_kl_sum / total_valid,
        approx_kl=approx_kl,
        clipfrac=clip_sum / total_valid,
        explained_var=float(explained_var),
    )

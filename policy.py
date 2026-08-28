import torch
import torch.nn as nn
from torch.nn import functional as F
import torchvision.transforms as transforms

from detr.main import build_ACT_model_and_optimizer, build_CNNMLP_model_and_optimizer
import IPython
e = IPython.embed

# Brush / command-delta action layout: [dx, dy, dz, drx, dry, drz]
ACTION_DIM_NAMES = ('dx', 'dy', 'dz', 'drx', 'dry', 'drz')


def parse_action_loss_dims(spec, state_dim=None):
    """Parse CLI/config action-loss dims into sorted unique indices.

    Accepts None (all dims), ints, or names from ACTION_DIM_NAMES.
    Examples: None, [2], ['dz'], ['dx', 'dz'], [0, 2].
    """
    if spec is None:
        return None
    if isinstance(spec, (str, int)):
        spec = [spec]
    # Allow comma/space-joined tokens from shell, e.g. "dx,dy,dz" or "dx dy dz"
    expanded = []
    for item in spec:
        if isinstance(item, str) and (',' in item or ' ' in item.strip()):
            parts = [p.strip() for p in item.replace(',', ' ').split() if p.strip()]
            expanded.extend(parts)
        else:
            expanded.append(item)
    spec = expanded
    if len(spec) == 0:
        raise ValueError('action_loss_dims must not be empty; omit it to train all dims')
    name_to_idx = {n: i for i, n in enumerate(ACTION_DIM_NAMES)}
    idxs = []
    for item in spec:
        if isinstance(item, int) or (isinstance(item, str) and item.lstrip('-').isdigit()):
            idx = int(item)
        else:
            key = str(item).strip().lower()
            if key not in name_to_idx:
                raise ValueError(
                    f'Unknown action dim {item!r}; expected index or one of {ACTION_DIM_NAMES}'
                )
            idx = name_to_idx[key]
        if idx < 0:
            raise ValueError(f'action_loss_dims index must be >= 0, got {idx}')
        if state_dim is not None and idx >= int(state_dim):
            raise ValueError(
                f'action_loss_dims index {idx} out of range for state_dim={state_dim}'
            )
        idxs.append(idx)
    return sorted(set(idxs))


def _normalize_bin_bound(value, name):
    """Accept scalar or per-dim sequence; return float or 1D float tensor-ready list."""
    if isinstance(value, (list, tuple)):
        vals = [float(v) for v in value]
        if len(vals) == 0:
            raise ValueError(f'{name} must not be empty')
        return vals[0] if len(vals) == 1 else vals
    if torch.is_tensor(value):
        flat = value.detach().float().reshape(-1)
        if flat.numel() == 0:
            raise ValueError(f'{name} must not be empty')
        if flat.numel() == 1:
            return float(flat.item())
        return [float(v) for v in flat.tolist()]
    # numpy scalar / array (dataset_stats.pkl may store either)
    try:
        import numpy as np
        if isinstance(value, np.ndarray):
            flat = value.astype(np.float64).reshape(-1)
            if flat.size == 0:
                raise ValueError(f'{name} must not be empty')
            if flat.size == 1:
                return float(flat[0])
            return [float(v) for v in flat.tolist()]
        if isinstance(value, (np.floating, np.integer)):
            return float(value)
    except ImportError:
        pass
    return float(value)


def _bounds_to_tensors(bin_min, bin_max, device=None, dtype=torch.float32):
    min_is_seq = isinstance(bin_min, (list, tuple))
    max_is_seq = isinstance(bin_max, (list, tuple))
    if min_is_seq != max_is_seq:
        raise ValueError('action_bin_min/max must both be scalar or both be per-dim sequences')
    if min_is_seq:
        if len(bin_min) != len(bin_max):
            raise ValueError(
                f'action_bin_min/max length mismatch: {len(bin_min)} vs {len(bin_max)}'
            )
        amin = torch.tensor(bin_min, dtype=dtype, device=device)
        amax = torch.tensor(bin_max, dtype=dtype, device=device)
        if torch.any(amin >= amax):
            raise ValueError('each action_bin_min must be < corresponding action_bin_max')
        return amin, amax, True
    amin = float(bin_min)
    amax = float(bin_max)
    if amin >= amax:
        raise ValueError('action_bin_min must be < action_bin_max')
    return amin, amax, False


def build_action_bin_centers(bin_min, bin_max, num_bins, device=None, dtype=torch.float32):
    amin, amax, per_dim = _bounds_to_tensors(bin_min, bin_max, device=device, dtype=dtype)
    if not per_dim:
        return torch.linspace(amin, amax, num_bins, device=device, dtype=dtype)
    centers = [
        torch.linspace(float(lo), float(hi), num_bins, device=device, dtype=dtype)
        for lo, hi in zip(amin.tolist(), amax.tolist())
    ]
    return torch.stack(centers, dim=0)  # [state_dim, num_bins]


def decode_discrete_bin_indices(bin_centers, bin_idx):
    """Map bin indices to centers. centers: [bins] or [state_dim, bins]; idx: [..., state_dim]."""
    if bin_centers.ndim == 1:
        return bin_centers[bin_idx]
    state_dim = bin_idx.shape[-1]
    if bin_centers.shape[0] != state_dim:
        raise ValueError(
            f'per-dim bin_centers dim0={bin_centers.shape[0]} != action dim={state_dim}'
        )
    arange = torch.arange(state_dim, device=bin_idx.device)
    while arange.ndim < bin_idx.ndim:
        arange = arange.unsqueeze(0)
    return bin_centers[arange.expand_as(bin_idx), bin_idx]


def sync_action_bin_bounds_from_centers(policy: "ACTPolicy") -> None:
    """Keep discretize min/max aligned with loaded action_bin_centers."""
    if not hasattr(policy, "action_bin_centers"):
        return
    centers = policy.action_bin_centers
    if centers.ndim == 1:
        lo = float(centers[0].item())
        hi = float(centers[-1].item())
        policy.action_bin_min = lo
        policy.action_bin_max = hi
        policy.action_bin_min_t = torch.tensor(lo, device=centers.device, dtype=centers.dtype)
        policy.action_bin_max_t = torch.tensor(hi, device=centers.device, dtype=centers.dtype)
    else:
        lo = [float(v) for v in centers[:, 0].detach().cpu().tolist()]
        hi = [float(v) for v in centers[:, -1].detach().cpu().tolist()]
        policy.action_bin_min = lo
        policy.action_bin_max = hi
        policy.action_bin_min_t = torch.tensor(lo, device=centers.device, dtype=centers.dtype)
        policy.action_bin_max_t = torch.tensor(hi, device=centers.device, dtype=centers.dtype)


class ACTPolicy(nn.Module):
    def __init__(self, args_override):
        super().__init__()
        model, optimizer = build_ACT_model_and_optimizer(args_override)
        self.model = model # CVAE decoder
        self.optimizer = optimizer
        self.kl_weight = args_override['kl_weight']
        self.action_type = args_override.get('action_type', 'continuous')
        self.num_action_bins = args_override.get('num_action_bins', 0)
        self.action_bin_min = _normalize_bin_bound(args_override.get('action_bin_min', -3.0), 'action_bin_min')
        self.action_bin_max = _normalize_bin_bound(args_override.get('action_bin_max', 3.0), 'action_bin_max')
        state_dim = args_override.get('state_dim')
        self.action_loss_dims = parse_action_loss_dims(
            args_override.get('action_loss_dims'), state_dim=state_dim
        )
        if self.action_loss_dims is not None:
            names = [
                ACTION_DIM_NAMES[i] if i < len(ACTION_DIM_NAMES) else str(i)
                for i in self.action_loss_dims
            ]
            print(f'Action loss dims (masked): indices={self.action_loss_dims} names={names}')
        if self.action_type == 'discrete':
            if self.num_action_bins <= 1:
                raise ValueError('num_action_bins must be > 1 for discrete ACT')
            bin_centers = build_action_bin_centers(
                self.action_bin_min, self.action_bin_max, self.num_action_bins
            )
            self.register_buffer('action_bin_centers', bin_centers)
            if isinstance(self.action_bin_min, list):
                self.register_buffer(
                    'action_bin_min_t',
                    torch.tensor(self.action_bin_min, dtype=torch.float32),
                    persistent=False,
                )
                self.register_buffer(
                    'action_bin_max_t',
                    torch.tensor(self.action_bin_max, dtype=torch.float32),
                    persistent=False,
                )
            else:
                self.register_buffer(
                    'action_bin_min_t',
                    torch.tensor(float(self.action_bin_min)),
                    persistent=False,
                )
                self.register_buffer(
                    'action_bin_max_t',
                    torch.tensor(float(self.action_bin_max)),
                    persistent=False,
                )
            print(
                f'Discrete bins={self.num_action_bins} '
                f'min={self.action_bin_min} max={self.action_bin_max}'
            )
        print(f'KL Weight {self.kl_weight}')

    def discretize_normalized_actions(self, actions):
        amin = self.action_bin_min_t
        amax = self.action_bin_max_t
        if amin.ndim == 0:
            actions = actions.clamp(float(amin), float(amax))
            scaled = (actions - float(amin)) / (float(amax) - float(amin))
        else:
            # actions: [B, T, state_dim]; amin/amax: [state_dim]
            actions = torch.maximum(actions, amin)
            actions = torch.minimum(actions, amax)
            scaled = (actions - amin) / (amax - amin)
        return torch.round(scaled * (self.num_action_bins - 1)).long()

    def __call__(self, qpos, image, actions=None, is_pad=None, task_id=None):
        env_state = None
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        image = normalize(image)
        if actions is not None: # training time
            actions = actions[:, :self.model.num_queries]
            is_pad = is_pad[:, :self.model.num_queries]

            a_hat, is_pad_hat, (mu, logvar) = self.model(qpos, image, env_state, actions, is_pad, task_id=task_id)
            total_kld, dim_wise_kld, mean_kld = kl_divergence(mu, logvar)
            loss_dict = dict()
            # valid_action: [B, T, 1] pad mask; optionally AND with per-dim train mask
            valid_action = ~is_pad.unsqueeze(-1)
            if self.action_loss_dims is not None:
                dim_mask = torch.zeros(
                    actions.shape[-1], device=actions.device, dtype=torch.bool
                )
                dim_mask[self.action_loss_dims] = True
                valid_action = valid_action & dim_mask.view(1, 1, -1)
            if self.action_type == 'continuous':
                all_l1 = F.l1_loss(actions, a_hat, reduction='none')
                selected_l1 = all_l1.masked_select(valid_action.expand_as(all_l1))
                l1 = selected_l1.mean() if selected_l1.numel() else a_hat.sum() * 0.0
                loss_dict['l1'] = l1
                imitation_loss = l1
            elif self.action_type == 'discrete':
                action_bins = self.discretize_normalized_actions(actions)
                ce = F.cross_entropy(
                    a_hat.reshape(-1, self.num_action_bins),
                    action_bins.reshape(-1),
                    reduction='none',
                ).view_as(actions)
                selected_ce = ce.masked_select(valid_action.expand_as(ce))
                ce = selected_ce.mean() if selected_ce.numel() else a_hat.sum() * 0.0
                loss_dict['ce'] = ce
                imitation_loss = ce
            else:
                raise ValueError(f'Unsupported action_type: {self.action_type}')
            loss_dict['kl'] = total_kld[0]
            loss_dict['valid_action_steps'] = (~is_pad).sum().detach()
            loss_dict['loss'] = imitation_loss + loss_dict['kl'] * self.kl_weight
            return loss_dict
        else: # inference time
            a_hat, _, (_, _) = self.model(qpos, image, env_state, task_id=task_id) # no action, sample from prior
            return a_hat

    def configure_optimizers(self):
        return self.optimizer

    def diagnose_task_conditioning(self, device=None, task_ids=(0, 1), **kwargs):
        if not hasattr(self.model, "diagnose_task_conditioning"):
            print("=== Task conditioning diagnostics ===")
            print("当前 model 不支持 task 诊断（非 DETRVAE）")
            return {"enabled": False, "task_token_is_none": True}
        return self.model.diagnose_task_conditioning(
            device=device, task_ids=task_ids, **kwargs
        )


class CNNMLPPolicy(nn.Module):
    def __init__(self, args_override):
        super().__init__()
        model, optimizer = build_CNNMLP_model_and_optimizer(args_override)
        self.model = model # decoder
        self.optimizer = optimizer

    def __call__(self, qpos, image, actions=None, is_pad=None):
        env_state = None # TODO
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        image = normalize(image)
        if actions is not None: # training time
            actions = actions[:, 0]
            a_hat = self.model(qpos, image, env_state, actions)
            mse = F.mse_loss(actions, a_hat)
            loss_dict = dict()
            loss_dict['mse'] = mse
            loss_dict['loss'] = loss_dict['mse']
            return loss_dict
        else: # inference time
            a_hat = self.model(qpos, image, env_state) # no action, sample from prior
            return a_hat

    def configure_optimizers(self):
        return self.optimizer

def kl_divergence(mu, logvar):
    batch_size = mu.size(0)
    assert batch_size != 0
    if mu.data.ndimension() == 4:
        mu = mu.view(mu.size(0), mu.size(1))
    if logvar.data.ndimension() == 4:
        logvar = logvar.view(logvar.size(0), logvar.size(1))

    klds = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    total_kld = klds.sum(1).mean(0, True)
    dimension_wise_kld = klds.mean(0)
    mean_kld = klds.mean(1).mean(0, True)

    return total_kld, dimension_wise_kld, mean_kld

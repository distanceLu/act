import torch
import torch.nn as nn
from torch.nn import functional as F
import torchvision.transforms as transforms

from detr.main import build_ACT_model_and_optimizer, build_CNNMLP_model_and_optimizer
import IPython
e = IPython.embed

class ACTPolicy(nn.Module):
    def __init__(self, args_override):
        super().__init__()
        model, optimizer = build_ACT_model_and_optimizer(args_override)
        self.model = model # CVAE decoder
        self.optimizer = optimizer
        self.kl_weight = args_override['kl_weight']
        self.action_type = args_override.get('action_type', 'continuous')
        self.num_action_bins = args_override.get('num_action_bins', 0)
        self.action_bin_min = args_override.get('action_bin_min', -3.0)
        self.action_bin_max = args_override.get('action_bin_max', 3.0)
        if self.action_type == 'discrete':
            if self.num_action_bins <= 1:
                raise ValueError('num_action_bins must be > 1 for discrete ACT')
            if self.action_bin_min >= self.action_bin_max:
                raise ValueError('action_bin_min must be < action_bin_max')
            bin_centers = torch.linspace(self.action_bin_min, self.action_bin_max, self.num_action_bins)
            self.register_buffer('action_bin_centers', bin_centers)
        print(f'KL Weight {self.kl_weight}')

    def discretize_normalized_actions(self, actions):
        actions = actions.clamp(self.action_bin_min, self.action_bin_max)
        scaled = (actions - self.action_bin_min) / (self.action_bin_max - self.action_bin_min)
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
            valid_action = ~is_pad.unsqueeze(-1)
            if self.action_type == 'continuous':
                all_l1 = F.l1_loss(actions, a_hat, reduction='none')
                l1 = (all_l1 * valid_action).mean()
                loss_dict['l1'] = l1
                imitation_loss = l1
            elif self.action_type == 'discrete':
                action_bins = self.discretize_normalized_actions(actions)
                ce = F.cross_entropy(
                    a_hat.reshape(-1, self.num_action_bins),
                    action_bins.reshape(-1),
                    reduction='none',
                ).view_as(actions)
                ce = ce.masked_select(valid_action.expand_as(ce)).mean()
                loss_dict['ce'] = ce
                imitation_loss = ce
            else:
                raise ValueError(f'Unsupported action_type: {self.action_type}')
            loss_dict['kl'] = total_kld[0]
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

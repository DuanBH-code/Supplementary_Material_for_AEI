"""Cardinality-independent relational network with a padded SB3 adapter."""
from . import common
import math
import numpy as np
import torch
from torch import nn
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from sb3_contrib.common.maskable.distributions import MaskableMultiCategoricalDistribution
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

torch.set_num_threads(1)


def block(a, b): return nn.Sequential(nn.Linear(a, b), nn.ReLU(), nn.LayerNorm(b))


def pool(x, mask):
    return (x*mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)


class RelationalNetwork(nn.Module):
    def __init__(self, hidden=32, attention_skip=True):
        super().__init__(); self.hidden = hidden; self.attention_skip = attention_skip
        self.building = block(18, hidden)
        self.unit_indices = [i for i in range(1, 17) if i not in (12, 15)]
        self.unit = block(len(self.unit_indices)+5, hidden)
        self.query = nn.Linear(hidden, hidden)
        self.global_net = block(hidden*2 + 16 + 7, hidden)
        self.pair = nn.Sequential(block(hidden*4+2, hidden), nn.Linear(hidden, 1))
        self.noop = nn.Sequential(block(hidden*3, hidden), nn.Linear(hidden, 1))
        self.value = nn.Sequential(block(hidden, hidden), nn.Linear(hidden, 1))
        self.alpha = nn.Parameter(torch.tensor(.1 if attention_skip else 0.), requires_grad=attention_skip)

    def forward(self, obs):
        bm, um = obs['building_mask'].float(), obs['unit_mask'].float()
        b = self.building(obs['buildings'].float())
        units = obs['units'].float()
        types = (units[:, :, 0]*4).round().long().clamp(0, 4)
        onehot = torch.nn.functional.one_hot(types, 5).float()
        u = self.unit(torch.cat([units[:, :, self.unit_indices], onehot], -1))
        scores = torch.bmm(self.query(u), b.transpose(1, 2)) / math.sqrt(self.hidden)
        scores_masked = scores.masked_fill(~bm[:, None, :].bool(), -1e9)
        context = torch.bmm(torch.softmax(scores_masked, -1), b)
        counts = torch.cat([bm.sum(1, keepdim=True)/100, um.sum(1, keepdim=True)/100,
                            (onehot*um[..., None]).sum(1)/10], -1)
        g = self.global_net(torch.cat([pool(b, bm), pool(u, um), obs['global'].float(), counts], -1))
        n, nu, nb = scores.shape; d = self.hidden
        pair_inputs = torch.cat([u[:, :, None, :].expand(n, nu, nb, d),
                                 b[:, None, :, :].expand(n, nu, nb, d),
                                 context[:, :, None, :].expand(n, nu, nb, d),
                                 g[:, None, None, :].expand(n, nu, nb, d), obs['edges'].float()], -1)
        logits = self.pair(pair_inputs).squeeze(-1) + self.alpha*scores
        noop = self.noop(torch.cat([u, context, g[:, None, :].expand(n, nu, d)], -1))
        logits = torch.cat([noop, logits], -1)
        valid = torch.cat([torch.ones_like(bm[:, :1]), bm], 1)[:, None, :].expand(n, nu, nb+1).bool().clone()
        valid[:, :, 1:] &= um[:, :, None].bool()
        return logits.masked_fill(~valid, -1e9), self.value(g)


class UnusedExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space): super().__init__(observation_space, 1)
    def forward(self, obs): raise RuntimeError('RelationalPolicy uses raw structured observations directly.')


class RelationalPolicy(MaskableActorCriticPolicy):
    def __init__(self, *args, hidden=32, attention_skip=True, **kwargs):
        self.rel_hidden = hidden; self.rel_skip = attention_skip
        kwargs['features_extractor_class'] = UnusedExtractor
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule):
        self.network = RelationalNetwork(self.rel_hidden, self.rel_skip)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _get_constructor_parameters(self):
        data=super()._get_constructor_parameters()
        data.update(hidden=self.rel_hidden,attention_skip=self.rel_skip)
        return data

    def distribution_values(self, obs, action_masks=None):
        logits, values = self.network(obs)
        dist = MaskableMultiCategoricalDistribution([logits.shape[2]] * logits.shape[1])
        dist.proba_distribution(logits.flatten(1))
        if action_masks is not None: dist.apply_masking(action_masks)
        return dist, values

    def forward(self, obs, deterministic=False, action_masks=None):
        dist, values = self.distribution_values(obs, action_masks)
        actions = dist.get_actions(deterministic=deterministic)
        return actions, values, dist.log_prob(actions)

    def evaluate_actions(self, obs, actions, action_masks=None):
        dist, values = self.distribution_values(obs, action_masks)
        # Joint PPO log probability remains the SUM. Normalize only entropy.
        if action_masks is not None:
            m = torch.as_tensor(action_masks, device=values.device).reshape(actions.shape[0], actions.shape[1], -1)
            decision_units = (m.sum(-1) > 1).sum(-1).clamp(min=1)
        else: decision_units = obs['unit_mask'].sum(-1).clamp(min=1)
        return values, dist.log_prob(actions), dist.entropy()/decision_units

    def get_distribution(self, obs, action_masks=None): return self.distribution_values(obs, action_masks)[0]
    def predict_values(self, obs): return self.network(obs)[1]


def tensor_obs(obs):
    return {k: torch.as_tensor(v, dtype=torch.float32).unsqueeze(0) for k, v in obs.items()}


def act(network, observation, action_masks):
    with torch.no_grad():
        logits, _ = network(tensor_obs(observation))
        mask = torch.as_tensor(action_masks, dtype=torch.bool).reshape_as(logits)
        return logits.masked_fill(~mask, -1e9).argmax(-1)[0].cpu().numpy()


def save_network(network, path, step):
    torch.save({'state_dict': network.state_dict(), 'hidden': network.hidden,
                'attention_skip': network.attention_skip, 'step': int(step)}, path)


def load_network(path):
    data = torch.load(path, map_location='cpu', weights_only=True)
    network = RelationalNetwork(data['hidden'], data['attention_skip'])
    network.load_state_dict(data['state_dict'], strict=True); network.eval()
    return network, data

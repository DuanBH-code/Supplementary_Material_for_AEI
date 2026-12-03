"""Self-contained copy of the variable-cardinality fusion policy core."""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sb3_contrib.common.maskable.distributions import MaskableMultiCategoricalDistribution
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

torch.set_num_threads(1)


def block(a: int, b: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(a, b), nn.ReLU(), nn.LayerNorm(b))


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (x * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp(min=1.0)


class FusionRelationalNetwork(nn.Module):
    unit_indices = [i for i in range(1, 17) if i not in (12, 15)]

    def __init__(self, hidden: int = 48, prior_gain: float = 0.45,
                 attention_gain: float = 0.12, bilinear_gain: float = 0.20):
        super().__init__()
        self.hidden = int(hidden)
        self.building = block(18, hidden)
        self.unit = block(len(self.unit_indices) + 5, hidden)
        self.query = nn.Linear(hidden, hidden)
        self.global_net = block(hidden * 2 + 16 + 7, hidden)
        self.pair = nn.Sequential(block(hidden * 4 + 2, hidden), nn.Linear(hidden, 1))
        self.noop = nn.Sequential(block(hidden * 3, hidden), nn.Linear(hidden, 1))
        self.value = nn.Sequential(block(hidden + 8, hidden), nn.Linear(hidden, 1))
        self.type_vectors = nn.Parameter(torch.randn(5, hidden) * 0.04)
        self.readiness = nn.Sequential(block(hidden + 3, hidden), nn.Linear(hidden, 1))
        self.type_noop_bias = nn.Parameter(torch.full((5,), -0.50))
        self.alpha = nn.Parameter(torch.tensor(float(attention_gain)))
        self.beta = nn.Parameter(torch.tensor(float(bilinear_gain)))
        self.prior_gain = nn.Parameter(torch.tensor(float(prior_gain)))

    def _observable_prior(self, buildings, units, edges):
        def col(i, default=0.0):
            value = buildings[..., i] if i < buildings.shape[-1] else torch.full_like(buildings[..., 0], default)
            return value[:, None, :]
        dist = edges[..., 0].clamp(0.0, 1.5)
        scanned, searched, triaged = col(12), col(13), col(14)
        estimated, discovered = col(9), col(10)
        rescue_ratio = col(11)
        accessibility, severity = col(8, 1.0), col(15)
        uncertainty, vulnerability = col(17, .5), col(5, .5)
        damage, collapse = col(6), col(7)
        completed = col(16)
        hazard = .45 * damage + .8 * collapse + .5 * vulnerability
        survivor = 3.0 * discovered + 1.25 * estimated
        access_need = 1.0 - accessibility
        utype = (units[..., 0] * 4).round().long().clamp(0, 4)
        scores = torch.stack([
            3.0 + 1.1 * uncertainty + .9 * severity + .6 * hazard + .25 * survivor - 2.4 * dist,
            2.2 + 1.3 * scanned + 1.0 * uncertainty + .75 * severity + .55 * hazard + .35 * survivor - 2.7 * dist,
            survivor + 1.0 * searched + .45 * scanned + .85 * severity + .5 * triaged + .5 * (1.0 - rescue_ratio) - 2.8 * dist,
            1.6 * (discovered > 0).float() + 2.4 * discovered + .7 * searched + .75 * severity + .35 * hazard - 2.6 * dist,
            2.8 * access_need + .95 * severity + .55 * hazard + .55 * survivor + .45 * (discovered > 0).float() - 2.0 * dist,
        ], dim=-1)
        typed = scores.gather(-1, utype[..., None, None].expand(*utype.shape, buildings.shape[1], 1)).squeeze(-1)
        return typed - 0.35 * completed

    def forward(self, obs):
        bm, um = obs["building_mask"].float(), obs["unit_mask"].float()
        buildings, units, edges = obs["buildings"].float(), obs["units"].float(), obs["edges"].float()
        b = self.building(buildings)
        types = (units[:, :, 0] * 4).round().long().clamp(0, 4)
        onehot = torch.nn.functional.one_hot(types, 5).float()
        u = self.unit(torch.cat([units[:, :, self.unit_indices], onehot], -1))
        scores = torch.bmm(self.query(u), b.transpose(1, 2)) / math.sqrt(self.hidden)
        scores_masked = scores.masked_fill(~bm[:, None, :].bool(), -1e9)
        context = torch.bmm(torch.softmax(scores_masked, -1), b)
        counts = torch.cat([bm.sum(1, keepdim=True) / 72.0, um.sum(1, keepdim=True) / 24.0,
                            (onehot * um[..., None]).sum(1) / 8.0], -1)
        g = self.global_net(torch.cat([masked_mean(b, bm), masked_mean(u, um), obs["global"].float(), counts], -1))
        n, nu, nb, d = scores.shape[0], scores.shape[1], scores.shape[2], self.hidden
        pair_inputs = torch.cat([u[:, :, None, :].expand(n, nu, nb, d), b[:, None, :, :].expand(n, nu, nb, d),
                                 context[:, :, None, :].expand(n, nu, nb, d), g[:, None, None, :].expand(n, nu, nb, d), edges], -1)
        base = self.pair(pair_inputs).squeeze(-1)
        typed = self.type_vectors[types][:, :, None, :]
        bilinear = (b[:, None, :, :] * typed).sum(-1)
        bilinear = bilinear - (bilinear * bm[:, None, :]).sum(-1, keepdim=True) / bm.sum(-1, keepdim=True).clamp(min=1.0)[:, None, :]
        readiness_in = torch.cat([b, buildings[..., 10:11], buildings[..., 8:9], buildings[..., 15:16]], -1)
        readiness = torch.relu(self.readiness(readiness_in)).squeeze(-1)
        readiness_weight = (types == 2).float() + .65 * (types == 3).float()
        prior = self._observable_prior(buildings, units, edges)
        logits_buildings = base + self.alpha * scores + self.beta * bilinear + self.prior_gain * prior + readiness_weight[:, :, None] * readiness[:, None, :]
        noop = self.noop(torch.cat([u, context, g[:, None, :].expand(n, nu, d)], -1)).squeeze(-1) + self.type_noop_bias[types]
        logits = torch.cat([noop[..., None], logits_buildings], -1)
        valid = torch.cat([torch.ones_like(bm[:, :1]), bm], 1)[:, None, :].expand(n, nu, nb + 1).bool().clone()
        valid[:, :, 1:] &= um[:, :, None].bool()
        value_counts = torch.cat([counts, (buildings[..., 10:11] * bm[..., None]).sum(1)], -1)
        return logits.masked_fill(~valid, -1e9), self.value(torch.cat([g, value_counts], -1))


class UnusedExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space): super().__init__(observation_space, 1)
    def forward(self, obs): raise RuntimeError("FusionPolicy consumes structured observations directly")


class FusionPolicy(MaskableActorCriticPolicy):
    def __init__(self, *args, hidden=48, prior_gain=.45, attention_gain=.12, bilinear_gain=.20, **kwargs):
        self.fusion_kwargs = dict(hidden=hidden, prior_gain=prior_gain, attention_gain=attention_gain, bilinear_gain=bilinear_gain)
        kwargs["features_extractor_class"] = UnusedExtractor
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule):
        self.network = FusionRelationalNetwork(**self.fusion_kwargs)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _get_constructor_parameters(self):
        data = super()._get_constructor_parameters(); data.update(self.fusion_kwargs); return data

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
        if action_masks is not None:
            m = torch.as_tensor(action_masks, device=values.device).reshape(actions.shape[0], actions.shape[1], -1)
            decisions = (m.sum(-1) > 1).sum(-1).clamp(min=1)
        else: decisions = obs["unit_mask"].sum(-1).clamp(min=1)
        return values, dist.log_prob(actions), dist.entropy() / decisions

    def get_distribution(self, obs, action_masks=None): return self.distribution_values(obs, action_masks)[0]
    def predict_values(self, obs): return self.network(obs)[1]


def dynamic_pack(raw):
    b, u = raw["buildings"].shape[0], raw["units"].shape[0]
    result = {"buildings": np.asarray(raw["buildings"], dtype=np.float32), "units": np.asarray(raw["units"], dtype=np.float32).copy(),
              "edges": np.zeros((u, b, 2), dtype=np.float32), "building_mask": np.ones(b, dtype=np.float32),
              "unit_mask": np.ones(u, dtype=np.float32), "global": np.concatenate([raw[k].ravel() for k in ["global", "time", "rescued", "dead", "resources"]]).astype(np.float32)}
    result["edges"][..., 0] = raw["node_to_node_dists"][b:b + u, :b]
    target_ids = np.rint(raw["units"][:, 12] * b).astype(int)
    result["edges"][..., 1] = target_ids[:, None] == np.arange(b)[None, :]
    result["units"][:, [12, 15]] = 0.0
    return result


def deterministic_action(network, packed, action_masks):
    with torch.no_grad():
        tensor = {k: torch.as_tensor(v, dtype=torch.float32).unsqueeze(0) for k, v in packed.items()}
        logits, _ = network(tensor)
        mask = torch.as_tensor(action_masks, dtype=torch.bool).reshape_as(logits)
        return logits.masked_fill(~mask, -1e9).argmax(-1)[0].cpu().numpy()


def save_network(network, path, step, config):
    torch.save({"state_dict": network.state_dict(), "step": int(step), "config": dict(config)}, path)


def load_network(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    network = FusionRelationalNetwork(**{k: data["config"][k] for k in ["hidden", "prior_gain", "attention_gain", "bilinear_gain"]})
    network.load_state_dict(data["state_dict"], strict=True); network.eval(); return network

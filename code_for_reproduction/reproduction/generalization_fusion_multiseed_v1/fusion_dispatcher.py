"""Frozen deployment combiner for the five-seed evaluation package."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from fusion_policy import dynamic_pack
from genlab.vendor.heuristic import _candidate_scores

DEFAULT = {
    "distance_delta": -2.0,
    "demand_delta": 1.0,
    "reservation_scale": 4.0,
    "readiness_gain": 0.0,
    "medical_gain": 0.0,
    "neural_gain": 0.03,
    "assignment": True,
}
RESERVATION = np.array([0.35, 0.45, 0.75, 0.55, 0.65])


class FusedDispatcher:
    def __init__(self, config=None, network=None):
        self.config = {**DEFAULT, **(config or {})}
        self.network = network

    def __call__(self, raw, mask):
        cfg = self.config
        b, u = raw["buildings"].shape[0], raw["units"].shape[0]
        masks = np.asarray(mask).reshape(u, b + 1)
        types = np.rint(raw["units"][:, 0] * 4).astype(int).clip(0, 4)
        buildings = raw["buildings"]
        distance = raw["node_to_node_dists"][b:b + u, :b].clip(0, 1.5)
        demand = 3 * buildings[:, 10] + 1.25 * buildings[:, 9]
        readiness = buildings[:, 13] * (1 - buildings[:, 11]) * demand
        medical_need = buildings[:, 10] * (1 - buildings[:, 14]) * (.5 + buildings[:, 15])
        scores = np.stack([_candidate_scores(raw, i, action_mask=masks[i]) for i in range(u)]).astype(np.float64)
        valid = (scores > -1e17) & masks[:, 1:]
        scores += -cfg["distance_delta"] * distance + cfg["demand_delta"] * demand
        scores += cfg["readiness_gain"] * (types == 2)[:, None] * readiness
        scores += cfg["medical_gain"] * (types == 3)[:, None] * medical_need
        if cfg["neural_gain"]:
            if self.network is None:
                raise ValueError("Nonzero neural_gain requires a loaded local checkpoint")
            import torch
            with torch.no_grad():
                obs = {k: torch.as_tensor(v).unsqueeze(0) for k, v in dynamic_pack(raw).items()}
                neural, _ = self.network(obs)
                neural = neural[0, :, 1:].numpy()
            count = valid.sum(-1, keepdims=True).clip(1)
            mean = (neural * valid).sum(-1, keepdims=True) / count
            scale = np.sqrt(((neural - mean) ** 2 * valid).sum(-1, keepdims=True) / count).clip(.1)
            scores += cfg["neural_gain"] * ((neural - mean) / scale).clip(-5, 5)
        scores[~valid] = -1e12
        actions = np.zeros(u, dtype=np.int64)
        for t in range(5):
            ids = np.flatnonzero((types == t) & valid.any(-1))
            if not len(ids):
                continue
            slots = len(ids)
            if cfg["assignment"]:
                expanded = np.repeat(scores[ids], slots, axis=1)
                expanded -= np.tile(np.arange(slots), b)[None, :] * RESERVATION[t] * cfg["reservation_scale"]
                rows, columns = linear_sum_assignment(expanded, maximize=True)
                actions[ids[rows]] = columns // slots + 1
            else:
                reserved = np.zeros(b)
                for i in ids:
                    j = (scores[i] - reserved * RESERVATION[t] * cfg["reservation_scale"]).argmax()
                    actions[i] = j + 1
                    reserved[j] += 1
        if not masks[np.arange(u), actions].all():
            raise AssertionError("FusedDispatcher selected an illegal action")
        return actions

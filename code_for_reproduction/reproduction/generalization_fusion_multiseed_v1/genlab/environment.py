"""Dynamic scenario wrapper and padded PPO observations; physics is vendored."""
from .common import ROOT
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from .vendor.environment import EnvConfig, QuakeRescueEnv, UNIT_TYPE_ORDER


def make_raw(cell, seed):
    return QuakeRescueEnv(EnvConfig(seed=int(seed), building_target_count=cell['buildings'],
        resource_pool=dict(zip(UNIT_TYPE_ORDER, cell['resources'])), survivor_count=cell['survivors'],
        osm_cache_dir=str(ROOT / 'data'), scenario_file=str(ROOT / 'data/hit_first_campus_2km_osm_scenario.json'),
        fast_observations=True, full_distance_observations=False))


def pack(raw, building_cap=None, unit_cap=None):
    b, u = raw['buildings'].shape[0], raw['units'].shape[0]
    bc, uc = building_cap or b, unit_cap or u
    if b > bc or u > uc: raise ValueError('Scenario exceeds training padding; use dynamic inference packing.')
    result = {'buildings': np.zeros((bc, 18), np.float32), 'units': np.zeros((uc, 17), np.float32),
              'edges': np.zeros((uc, bc, 2), np.float32), 'building_mask': np.zeros(bc, np.float32),
              'unit_mask': np.zeros(uc, np.float32),
              'global': np.concatenate([raw[k].ravel() for k in ['global', 'time', 'rescued', 'dead', 'resources']]).astype(np.float32)}
    result['buildings'][:b] = raw['buildings']; result['units'][:u] = raw['units']
    result['building_mask'][:b] = 1; result['unit_mask'][:u] = 1
    result['edges'][:u, :b, 0] = raw['node_to_node_dists'][b:b+u, :b]
    # Replace arbitrary target IDs by equivariant unit–candidate relations.
    target_ids = np.rint(raw['units'][:, 12] * b).astype(int)
    result['edges'][:u, :b, 1] = (target_ids[:, None] == np.arange(b)[None, :])
    result['units'][:, [12, 15]] = 0  # target building/survivor numeric IDs never enter the network
    return result


class ScenarioEnv(gym.Env):
    def __init__(self, cells, seed, building_cap=48, unit_cap=16, shaping=True):
        self.cells = cells; self.seed_value = seed; self.rng = np.random.default_rng(seed)
        self.bc = building_cap; self.uc = unit_cap; self.shaping = shaping; self.raw_env = None
        self.action_space = spaces.MultiDiscrete(np.full(self.uc, self.bc + 1))
        self.observation_space = spaces.Dict({
            'buildings': spaces.Box(-np.inf, np.inf, (self.bc, 18), np.float32),
            'units': spaces.Box(-np.inf, np.inf, (self.uc, 17), np.float32),
            'edges': spaces.Box(0, 1, (self.uc, self.bc, 2), np.float32),
            'building_mask': spaces.Box(0, 1, (self.bc,), np.float32),
            'unit_mask': spaces.Box(0, 1, (self.uc,), np.float32),
            'global': spaces.Box(-np.inf, np.inf, (16,), np.float32)})

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None: self.rng = np.random.default_rng(seed)
        self.cell = self.cells[int(self.rng.integers(len(self.cells)))]
        self.episode_seed = int(self.rng.integers(10_000_000, 900_000_000))
        if self.raw_env is not None: self.raw_env.close()
        self.raw_env = make_raw(self.cell, self.episode_seed)
        raw, info = self.raw_env.reset(seed=self.episode_seed)
        self.b, self.u = raw['buildings'].shape[0], raw['units'].shape[0]
        return pack(raw, self.bc, self.uc), info

    def action_masks(self):
        m = np.zeros((self.uc, self.bc + 1), bool)
        m[:, 0] = True
        m[:self.u, :self.b+1] = self.raw_env.action_masks().reshape(self.u, self.b+1)
        return m.ravel()

    def step(self, action):
        action = np.asarray(action, dtype=int)
        masks = self.action_masks().reshape(self.uc, self.bc+1)
        if not masks[np.arange(self.uc), action].all(): raise ValueError('Illegal/padding action')
        raw, reward, term, trunc, info = self.raw_env.step(action[:self.u])
        info = dict(info)
        if self.shaping:
            facts = info.get('step_facts', {})
            shaping = -.001 + sum(float(facts.get(k, 0))*v for k, v in {
                'new_scans': .02, 'new_searches': .05, 'new_discoveries': .05,
                'new_triaged': .05, 'cleared_delta': .10, 'invalid_assignments': -.10}.items())
            shaping -= .03 * float((masks[:self.u, 1:].any(1) & (action[:self.u] == 0)).sum())
            reward += shaping; info['reward_shaping_total'] = shaping
        info['training_cell'] = self.cell['id']; info['scenario_seed'] = self.episode_seed
        return pack(raw, self.bc, self.uc), float(reward), term, trunc, info

    def close(self):
        if self.raw_env is not None: self.raw_env.close()

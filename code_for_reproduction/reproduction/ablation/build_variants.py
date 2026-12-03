"""Generate isolated, reviewable ablation sources from frozen historical code."""
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent


def replace_once(text, old, new):
    assert text.count(old) == 1, (old[:100], text.count(old))
    return text.replace(old, new, 1)


CORRECT_CONTEXT = '''        # Observable unit-to-building context, not invented road-node topology.
        # Ground-unit distance summaries are already normalized by the environment.
        buildings_raw = obs["buildings"]
        gd = obs["node_to_node_dists"][:, self.n_buildings+3:self.n_buildings+self.n_units, :self.n_buildings]
        clearance_raw = th.stack([gd.mean(1), gd.amin(1), (gd < 1.0).float().mean(1),
                                  buildings_raw[:, :, 8]], dim=-1)
        clearance_raw = (clearance_raw-clearance_raw.mean(1, keepdim=True)) / (clearance_raw.std(1, keepdim=True)+1e-8)
        clearance_ctx = self.clearance_encoder(clearance_raw)

'''
CORRECT_URGENCY = '''        # Real fields: discovered-rescuable fraction, damage state, accessibility.
        time_since_discovery = buildings_raw[:, :, 10]
        unrescued_count = buildings_raw[:, :, 6]
        time_since_triage = buildings_raw[:, :, 8]
        urgency_score = buildings_raw[:, :, 10] * (1.0 + buildings_raw[:, :, 15]) / (0.25 + buildings_raw[:, :, 8])
'''


def definition(source, label, **kwargs):
    return dict(source_trial=source, label=label, **kwargs)


VARIANTS = {
    'B0': definition('0000', 'Historical flat PPO, 262144 steps', budget=262144, schedule='constant', select_best=False),
    'B1': definition('0000', 'Flat PPO, matched long budget and checkpoint selection'),
    'A0': definition('0012', 'Entity attention, no direct attention logits', attention_off=True),
    'A1': definition('0012', 'A0 plus direct attention logits'),
    'A2': definition('0012', 'A1 plus peer-logit suppression', add_peer=True),
    'A3_original': definition('0017', 'A2 plus historical misindexed features'),
    'A3_correct': definition('0017', 'A2 plus observable correctly indexed features', correct_features=True),
    'R0': definition('0017', 'Correct features, passivity penalty off', correct_features=True, passivity=0),
    'R2_counter': definition('0019', 'Correct features plus historical backlog counter', correct_features=True),
    'R3_observed': definition('0019', 'Correct features plus observable backlog', correct_features=True, observed_backlog=True),
    'H1_original': definition('0025', 'Observed backlog plus original current-state auxiliary training', correct_features=True, observed_backlog=True, freeze_zero_bias=True, auxiliary='current'),
    'H1_isolated': definition('0025', 'Current-state auxiliary targets, head outputs detached from PPO', correct_features=True, observed_backlog=True, freeze_zero_bias=True, auxiliary='current_isolated'),
    'H2_future': definition('0025', 'Future per-building rescue/death events, head outputs detached from PPO', correct_features=True, observed_backlog=True, freeze_zero_bias=True, auxiliary='future'),
    'D0': definition('0027', 'Historical 0029 parent: no distance branch', auxiliary='current'),
    'D1': definition('0029', 'Exact historical 0029 implementation', auxiliary='current'),
    'D1_fixed': definition('0029', 'Historical small distance, explicitly fixed bias parameters', auxiliary='current', fixed_bias=True),
    'D2': definition('0029', 'Normalized distance once, explicit fixed scale', auxiliary='current', fixed_bias=True, distance_divisor=1),
    'D3': definition('0029', 'Normalized distance once, trainable distance scale', auxiliary='current', fixed_bias=True, distance_divisor=1, train_distance=True),
    'O1': definition('0029', 'Historical 0029 with all missing optimizer parameters registered', auxiliary='current', fix_optimizer=True),
}
ALIASES = {'R1':'A3_correct', 'R2_none':'A3_correct', 'H0':'R3_observed', 'O0':'D1'}
CONTRASTS = [('B1','B0'),('A1','A0'),('A2','A1'),('A3_original','A2'),
             ('A3_correct','A3_original'),('A3_correct','R0'),('R2_counter','A3_correct'),
             ('R3_observed','R2_counter'),('H1_original','R3_observed'),
             ('H1_isolated','H1_original'),('H2_future','H1_isolated'),
             ('D1','D0'),('D1_fixed','D1'),('D2','D1_fixed'),('D3','D2'),('O1','D1')]


def build():
    registry = {}
    for name, config in VARIANTS.items():
        text = (HERE/'sources'/f"trial_{config['source_trial']}.py").read_text()
        text = text.replace('from scripts.quake_rescue_env import', 'from sources.quake_rescue_env import')
        if config.get('attention_off'):
            text = replace_once(text, 'self.attn_logit_scale = nn.Parameter(th.tensor(0.1))',
                                'self.attn_logit_scale = nn.Parameter(th.tensor(0.0), requires_grad=False)')
        if config.get('add_peer'):
            text=replace_once(text,'        return self.action_dist.proba_distribution(mean_actions)', '''        logits = mean_actions.reshape(-1, 12, 37)
        building_logits = logits[:, :, 1:]
        for idx in ([0, 1, 2], [3, 4], [5, 6, 7, 8], [10, 11]):
            peers = (building_logits[:, idx, :].sum(1, keepdim=True)-building_logits[:, idx, :]) / (len(idx)-1)
            building_logits[:, idx, :] = building_logits[:, idx, :] - 0.3*peers
        logits[:, :, 1:] = building_logits
        return self.action_dist.proba_distribution(logits.reshape(-1,444))''')
        if config.get('correct_features'):
            start = text.index('        # --- Clearance context computation ---')
            end = text.index('        # --- Building encoding with clearance context', start)
            text = text[:start]+CORRECT_CONTEXT+text[end:]
            start = text.index('        time_since_discovery = buildings_raw')
            end = text.index('        # Normalize urgency_score',start)
            text = text[:start]+CORRECT_URGENCY+text[end:]
        if config.get('passivity') == 0:
            text = replace_once(text, 'passivity_penalty_weight: float = 0.03', 'passivity_penalty_weight: float = 0.0')
        if config.get('observed_backlog'):
            start = text.index("        new_disc = facts.get('new_discoveries', 0)")
            end = text.index('        shaping += backlog_penalty', start)
            text = text[:start]+'''        # Exact count recoverable from observed discovered-rescuable fraction.
        self.backlog_count = float(np.sum(obs['buildings'][:, 10])) * float(_unwrap_env(self.env).survivor_count)
        backlog_penalty = -cfg.backlog_penalty_weight * self.backlog_count
'''+text[end:]
        if config.get('freeze_zero_bias'):
            text = text.replace('nn.Parameter(th.zeros(1))', 'nn.Parameter(th.zeros(1), requires_grad=False)')
        if config.get('fixed_bias'):
            text = text.replace('nn.Parameter(th.zeros(1))', 'nn.Parameter(th.zeros(1), requires_grad=False)')
            if not config.get('train_distance'):
                text = replace_once(text,'self.dist_skip_scale = nn.Parameter(th.tensor(0.5))',
                                    'self.dist_skip_scale = nn.Parameter(th.tensor(0.5), requires_grad=False)')
        if config.get('distance_divisor'):
            text = replace_once(text,'DIST_MAX_NORM = 2000.0',f"DIST_MAX_NORM = {float(config['distance_divisor'])}")
        if config.get('auxiliary') in ['current_isolated','future']:
            text = replace_once(text,'return th.cat([features, aux_rescue_logits, aux_death_logits], dim=-1)',
                                'return th.cat([features, aux_rescue_logits.detach(), aux_death_logits.detach()], dim=-1)')
        if config.get('train_distance') or config.get('fix_optimizer'):
            anchor = '    def _get_action_dist_from_latent(self, latent_pi: th.Tensor):'
            # Insert at the end of the subclass constructor, after all nn.Parameters exist.
            insertion = '''        present = {id(p) for group in self.optimizer.param_groups for p in group['params']}
        missing = [p for p in self.parameters() if p.requires_grad and id(p) not in present]
        if missing:
            self.optimizer.add_param_group({'params': missing})

'''
            text = replace_once(text, anchor, insertion+anchor)
        text += '\n# Experiment metadata (the historical comments above are not authoritative).\n'
        text += 'EXPERIMENT_CONFIG = '+repr(config)+'\n'
        compile(text,str(HERE/'sources/variants'/f'{name}.py'),'exec')
        dest=HERE/'sources/variants'/f'{name}.py'
        dest.write_text(text)
        registry[name] = {**config, 'source_sha256':hashlib.sha256(text.encode()).hexdigest(),
                          'source_path':str(dest.relative_to(HERE))}
    for name in ['heuristic','eval_diagnostics']:
        p=HERE/'sources'/f'{name}.py'
        text=p.read_text().replace('from scripts.quake_rescue_env import','from sources.quake_rescue_env import').replace('from scripts.heuristic import','from sources.heuristic import')
        p.write_text(text)
    (HERE/'configs/variants.json').write_text(json.dumps({'variants':registry,'aliases':ALIASES,'contrasts':CONTRASTS},indent=2)+'\n')
    print(f'Built {len(registry)} distinct variants and {len(ALIASES)} aliases.')


if __name__ == '__main__':
    build()

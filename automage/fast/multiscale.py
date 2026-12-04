"""Resolution-specific prompts, coherent cover decisions and bounded detail views."""
import time
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from .common import ROOT, POLICY, NCLASS, dictionary, entries, role_ids, save, sha
from .summary_state import SummaryState as BaseSummary
from . import engine as engine_module, summary_state as summary_module

RULES = POLICY.get('multiscale', {})
_original_fields = engine_module.fields


def class_id(name):
    return next((i + 1 for i, c in enumerate(dictionary('fine')['classes'])
                 if c['name'].casefold() == str(name).casefold()), None)


def threshold(cid):
    name = dictionary('fine')['classes'][cid - 1]['name'] if cid else ''
    return RULES.get('class_thresholds', {}).get(name, RULES.get('detection_threshold', .5))


def _apply_fields(result, kind='fine'):
    p, s = _original_fields(result, kind)
    if kind != 'fine' or result.get('_multiscale_fields'):
        return p, s
    exponent = RULES.get('presence_exponent', 1.)
    if exponent != 1:
        p[:] = 0
        for e, a, pr in zip(result['entries'], result['probabilities'], result['presence']):
            np.maximum(p[e['class_id']], np.nan_to_num(a).astype('float32') * pr**exponent,
                       out=p[e['class_id']])
    for family in RULES.get('family_prompts', {}).values():
        fallback_id = class_id(family['fallback'])
        if fallback_id is None:
            continue
        generic = np.zeros((1008, 1008), 'float32')
        for e, a, pr in zip(result['entries'], result['probabilities'], result['presence']):
            if e.get('family_support') == family['family']:
                np.maximum(generic, np.nan_to_num(a).astype('float32') * pr**exponent, out=generic)
        if generic.any():
            member_ids = [cid for name in family['members'] if (cid := class_id(name)) is not None]
            detailed = np.maximum.reduce([p[cid] for cid in member_ids]) if member_ids else np.zeros_like(generic)
            fallback = generic * (1 - np.minimum(detailed / np.maximum(generic, 1e-6), 1))
            np.maximum(p[fallback_id], fallback, out=p[fallback_id])
    p[0] = 0
    mode = RULES.get('stack', 'none')
    if mode != 'none':
        order = [cid for name in RULES.get('stack_order', []) if (cid := class_id(name)) is not None]
        raw = p.copy()
        top = raw.max(0)
        for rank, cid in enumerate(order, 1):
            supported = s[cid] >= RULES.get('stack_confidence', .5)
            if mode == 'conditional':
                supported &= raw[cid] >= top * .65
            # This is a decision preference, not a calibrated probability.
            p[cid][supported] += rank * .06 if mode == 'conditional' else 1 + rank * .1
    result['_multiscale_fields'] = True
    return p, s


def fields(result, kind='fine'):
    with engine_module._FIELDS_LOCK:
        return _apply_fields(result, kind)


engine_module.fields = fields
summary_module.fields = fields


class SummaryState(BaseSummary):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.broad = None
        self.context_evidence = np.zeros(self.shape, self.dtype)
        self.coarse_disagreement = np.zeros(self.shape, bool)

    def add(self, path, result, meta):
        if meta['kind'] == 'context' and self.size > 1600:
            self.context.append(str(path))
            self.cached = None
        else:
            super().add(path, result, meta)
        competition = RULES.get('context_competition', {})
        if meta['kind'] == 'context':
            for entry, a, pr in zip(result['entries'], result['probabilities'], result['presence']):
                if entry['prompt'] == competition.get('prompt'):
                    sl, q = self.scene.project(np.nan_to_num(a).astype('float32') * pr,
                                               meta['rect'], self.shape, True)
                    if sl is not None:
                        np.maximum(self.context_evidence[sl], q, out=self.context_evidence[sl], casting='unsafe')
        if meta['kind'] == 'fine' and meta['gsd_m'] >= .22:
            row = self.rows[len(self.views)]
            sl = row['slice']
            if self.broad is None:
                self.broad = {k: np.zeros(self.shape, 'uint8' if k == 'cls' else self.dtype)
                              for k in ['quality', 'top', 'margin', 'anchor', 'cls']}
            self.coarse_disagreement[sl] |= ((self.broad['cls'][sl] > 0)
                                            & (self.broad['cls'][sl] != row['cls'])
                                            & (np.minimum(self.broad['top'][sl], row['top']) >= .1))
            take = row['quality'] > self.broad['quality'][sl]
            for k in self.broad:
                np.copyto(self.broad[k][sl], row[k], where=take, casting='unsafe')

    def decision(self):
        if self.cached is not None:
            return self.cached
        d = super().decision()
        cuts = np.array([threshold(k) for k in range(NCLASS)])
        accepted = (d['support'] >= cuts[d['candidate']]) & (d['candidate'] > 0) & self.valid
        d['classes'][accepted] = d['candidate'][accepted]
        d['unresolved'][accepted] = False
        d['provenance'][accepted] = 1
        if RULES.get('protect_broad') and self.broad is not None:
            broad, fine = self.broad['cls'], d['candidate']
            protected = (np.isin(broad, role_ids('protected_broad_surfaces'))
                         & (self.broad['top'] >= .22) & (self.broad['margin'] >= .18))
            hardscape = np.isin(fine, role_ids('hardscape_conflicts'))
            water_conflict = np.isin(broad, role_ids('water')) & np.isin(fine, role_ids('water_conflicts'))
            switch = protected & (hardscape | water_conflict) & (d['support'] < RULES.get('override_anchor', .8))
            d['candidate'][switch] = broad[switch]
            d['classes'][switch] = broad[switch]
            d['score'][switch] = self.broad['top'][switch]
            d['unresolved'][switch] = False
            d['provenance'][switch] = 6
        competition = RULES.get('context_competition', {})
        source_id, target_id = class_id(competition.get('from_class')), class_id(competition.get('to_class'))
        if source_id is not None and target_id is not None:
            context = self.context_evidence >= competition.get('minimum_context', .5)
            if context.any():
                target = self.coarse_probability(target_id)
                source = self.coarse_probability(source_id)
                hit = (context & (d['candidate'] == source_id)
                       & (target >= competition.get('minimum_cover', .3))
                       & (target >= source * competition.get('relative_cover', .65)) & self.valid)
                d['classes'][hit] = target_id
                d['candidate'][hit] = target_id
                d['score'][hit] = target[hit]
                d['unresolved'][hit] = False
                d['provenance'][hit] = 7
        if RULES.get('dense_completion'):
            fill = d['unresolved'] & (d['candidate'] > 0)
            d['classes'][fill] = d['candidate'][fill]
            d['unresolved'][fill] = False
            d['provenance'][fill] = 5
        d['uncertain'] = (d['unresolved'] | d['conflict'] | (d['margin'] < .15) | (d['provenance'] == 5)) & self.valid
        self.cached = d
        return d


def route_entries(kind, gsd):
    es = entries(kind)
    group = 'broad' if gsd >= .75 else 'medium' if gsd >= .22 else 'detail'
    if kind == 'context':
        selection = RULES.get('context_terms', {}).get('broad' if gsd >= .75 else 'medium')
        return [dict(e, detection_threshold=RULES.get('context_detection_threshold', .5))
                for e in es if selection is None or e['prompt'] in selection]
    plans = RULES.get('terms', {})
    if group in plans:
        # Existing terms follow the policy order. New dictionary terms without
        # a scale assignment participate at every scale, rather than disappearing.
        known = {p for names in plans.values() for p in names}
        ordered = [e for name in plans[group] for e in es if e['prompt'] == name]
        ordered += [e for e in es if e['prompt'] not in known]
        es = ordered or es
    out = []
    for original in es:
        e = dict(original, band=len(out) + 1)
        family = RULES.get('family_prompts', {}).get(e['prompt'])
        if family and class_id(family['fallback']) is not None:
            e['class_id'] = 0
            e['family_support'] = family['family']
        e['detection_threshold'] = threshold(e['class_id'])
        e['resolution_group'] = group
        out.append(e)
    return out


def filter_result(result, es):
    thresholds = {e['prompt']: e.get('detection_threshold', .5) for e in es}
    keep = [i for i, r in enumerate(result['records']) if r['score'] >= thresholds[r['prompt']] and r['class_id'] > 0]
    result['records'] = [result['records'][i] for i in keep]
    result['masks'] = result['masks'][keep]
    return result


def run_strategy(scene, engine, policy, strategy):
    start = time.perf_counter()
    out = ROOT / 'runs' / scene.name / strategy
    out.mkdir(parents=True, exist_ok=True)
    state = SummaryState(scene, policy, size=1000)
    requests = []

    def run(rect, kind='fine', reason='', reassessment=False):
        engine.next_meta = {'whole_object': rect[2] > 1008, 'reassessment': reassessment}
        p, r, m = engine.run(rect, kind=kind, reason=reason)
        state.add(p, r, m)
        requests.append(m)
        return p, r, m

    side = round(1008 / scene.gsd)
    context = [round((scene.width - side) / 2), round((scene.height - side) / 2), side, side]
    run(context, 'context', '1 m setting and parent objects')
    run(context, 'fine', '1 m broad physical cover')
    if RULES.get('medium_context'):
        run([0, 0, scene.width, scene.height], 'context', 'medium-scale physical grouping, same image encoding')
    run([0, 0, scene.width, scene.height], reason='complete source tile; object and surface context')
    selected = []
    budget = RULES.get('detail_budget', policy.get('native_budget', 2))
    stop_metrics = {}
    if RULES.get('homogeneous_early_stop'):
        d = state.decision()
        hist = np.bincount(d['classes'][state.valid], minlength=NCLASS)
        modal = int(hist.argmax())
        share = float(hist[modal] / max(hist.sum(), 1))
        decisive = float(((d['provenance'] != 5) & (d['margin'] >= .15) & state.valid).sum() / max(state.valid.sum(), 1))
        stop_metrics = {'dominant_class': modal, 'dominant_share': share, 'decisive_fraction': decisive, 'planned_detail_budget': budget}
        if modal in role_ids('homogeneous_surfaces') and share >= .95 and decisive >= .90:
            budget = 0
            stop_metrics['reason'] = 'homogeneous broad surface with decisive cover evidence'
        stop_metrics['effective_detail_budget'] = budget
    for step in range(budget):
        risk, d = state.risk()
        if RULES.get('challenge_coarse_conflicts'):
            risk = risk + state.coarse_disagreement.astype('float32') * 1.5
        risk = ndi.gaussian_filter(risk.astype('float32'), 10)
        for x, y, w, h in selected:
            xa, ya = int(x / scene.width * 1000), int(y / scene.height * 1000)
            xb, yb = int((x + w) / scene.width * 1000), int((y + h) / scene.height * 1000)
            risk[max(0, ya):min(1000, yb), max(0, xa):min(1000, xb)] *= .05
        risk[~state.valid] = 0
        y, x = np.unravel_index(np.argmax(risk), risk.shape)
        patch = d['classes'][max(0, y - 30):min(1000, y + 31), max(0, x - 30):min(1000, x + 31)]
        small = float(np.isin(patch, role_ids('detail_feature_priority')).mean())
        challenged = RULES.get('challenge_coarse_conflicts') and state.coarse_disagreement[y, x]
        target = scene.gsd if small > .4 and (step % 2 == 1 or challenged) else max(scene.gsd, .15)
        width = round(1008 * target / scene.gsd)
        cx, cy = x / 1000 * scene.width, y / 1000 * scene.height
        rect = [int(np.clip(round(cx - width / 2), 0, scene.width - width)),
                int(np.clip(round(cy - width / 2), 0, scene.height - width)), width, width]
        if rect in selected:
            break
        selected.append(rect)
        run(rect, reason=f'adaptive detail: hardscape fraction {small:.3f}, target GSD {target:.5f}', reassessment=True)
    state.snapshot(out / 'final_state.json', len(requests), None, 'budgeted multi-resolution classification')
    manifest = {'strategy': strategy, 'policy': policy,
                'policy_sha256': sha(ROOT / 'policies' / f"{policy['version']}.json"),
                'views': state.views, 'context_views': state.context, 'requests': requests,
                'wall_seconds': time.perf_counter() - start, 'reference_labels_read': False,
                'early_stop': stop_metrics,
                'native_views': sum(m['kind'] == 'fine' and m['gsd_m'] < scene.gsd * 1.1 for m in requests),
                'native_prompt_evaluations': sum(m['prompts'] for m in requests if m['kind'] == 'fine' and m['gsd_m'] < scene.gsd * 1.1),
                'native_area_fraction': float(state.native[state.valid].mean())}
    save(out / 'manifest.json', manifest)
    return manifest

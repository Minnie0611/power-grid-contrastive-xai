"""Proposal pilot: fixed CNN, raw-input contrastive IG and replacement tests.

Run: python contrastive_xai.py --events-per-group 2 --steps 64
This is a pilot, not the complete preregistered three-method experiment.
"""
import argparse
import ast
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent


def upstream_definitions():
    """Reuse exact upstream definitions without importing SHAP/plotting/training.

    Only selected definitions are executed, never the upstream main pipeline.
    The source hash is saved with every run to make this dependency explicit.
    """
    source = (ROOT / 'rebuild_experiments.py').read_text(encoding='utf-8')
    names = {'generate_event', 'extract_features', 'generate_dataset',
             '_normalize_raw', 'FaultCNN1D'}
    tree = ast.parse(source)
    selected = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                and n.name in names]
    if {n.name for n in selected} != names:
        raise RuntimeError('Upstream API changed; review the adapter.')
    scope = {'np': np, 'torch': torch, 'nn': torch.nn, 'FEATURE_NAMES': list(range(15))}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(ROOT / 'rebuild_experiments.py'), 'exec'), scope)
    return scope


class RawModel(torch.nn.Module):
    """Differentiate through the actual per-event/channel preprocessing."""
    def __init__(self, cnn):
        super().__init__()
        self.cnn = cnn

    def forward(self, raw):
        # raw shape B, time, channel; population SD matches numpy.std.
        mean = raw.mean(dim=1, keepdim=True)
        sd = raw.std(dim=1, keepdim=True, correction=0)
        normalized = torch.where(sd > 1e-8, (raw - mean) / sd.clamp_min(1e-8), raw)
        return self.cnn(normalized.transpose(1, 2))


def gap(model, raw, p, q):
    logits = model(raw)
    return logits[:, p] - logits[:, q]


def integrated_gradients(model, x, reference, p, q, steps):
    """Trapezoid quadrature; signed attribution in original signal units."""
    total = torch.zeros_like(x)
    for start in range(0, steps + 1, 16):
        indices = torch.arange(start, min(start + 16, steps + 1))
        alpha = indices.float().view(-1, 1, 1) / steps
        points = (reference + alpha * (x - reference)).requires_grad_(True)
        gradient = torch.autograd.grad(gap(model, points, p, q).sum(), points)[0]
        weights = torch.ones(len(indices))
        weights[(indices == 0) | (indices == steps)] = 0.5
        total += (gradient * weights[:, None, None]).sum(dim=0, keepdim=True)
    attrs = (x - reference) * total / steps
    with torch.no_grad():
        delta = float((gap(model, x, p, q) - gap(model, reference, p, q)).item())
    residual = float(attrs.sum().item() - delta)
    return attrs.detach().numpy()[0], residual, delta


def replace_segments(x, reference, indices):
    changed = x.copy()
    for index in indices:
        channel, segment = divmod(int(index), 10)
        changed[segment * 50:(segment + 1) * 50, channel] = reference[segment * 50:(segment + 1) * 50, channel]
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--events-per-group', type=int, default=2)
    parser.add_argument('--steps', type=int, default=64)
    parser.add_argument('--random-repeats', type=int, default=20)
    parser.add_argument('--seed', type=int, default=20261108)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs_contrastive' / 'pilot')
    args = parser.parse_args()
    if min(args.events_per_group, args.steps, args.random_repeats) < 1:
        parser.error('Counts must be positive.')
    if args.output.exists():
        parser.error('Output already exists; choose a new --output to preserve the decision log.')
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    upstream = upstream_definitions()
    checkpoint = ROOT / 'outputs_revision/checkpoints/1D-CNN_proposed_seed42.pt'
    args.output.mkdir(parents=True)
    settings = dict(vars(args), output=str(args.output), pilot=True,
                    timestamp_utc=datetime.now(timezone.utc).isoformat(),
                    checkpoint=str(checkpoint.relative_to(ROOT)),
                    checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    generator_sha256=hashlib.sha256((ROOT / 'rebuild_experiments.py').read_bytes()).hexdigest(),
                    dataset={'n_events': 50000, 'global_seed': 0, 'split_seed': 42},
                    grid=[4, 10], budgets=[1, 2, 4, 8],
                    reference='nearest training Normal by pre-event (first 100 samples) channel RMS distance, scaled by training Normal channel SD',
                    sampling='seeded random per predicted-direction x correct/confused group; true label restricted to pair',
                    attribution_space='raw waveform including differentiable per-event normalization',
                    pending=['LIME', 'Occlusion', 'noise stability', 'reference sensitivity',
                             'simulator interventions', 'domain-source validation', 'formal decision log'])
    (args.output / 'decision_log.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
    cache = ROOT / 'data/clean/contrastive_dataset.npz'
    if cache.exists():
        with np.load(cache) as data:
            if str(data['source_hash']) != settings['generator_sha256']:
                raise RuntimeError('Dataset cache source mismatch; regenerate in a new cache.')
            raw, labels = data['raw'], data['labels']
    else:
        _, raw, labels = upstream['generate_dataset'](50000, global_seed=0)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, raw=raw, labels=labels, source_hash=settings['generator_sha256'])
    train_val, test = train_test_split(np.arange(len(labels)), test_size=.15,
                                       random_state=42, stratify=labels)
    train, _ = train_test_split(train_val, test_size=.176,
                                random_state=42, stratify=labels[train_val])
    cnn = upstream['FaultCNN1D']()
    cnn.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    model = RawModel(cnn.eval()).eval()
    with torch.no_grad():
        logits = torch.cat([model(torch.from_numpy(raw[test[i:i+128]]))
                            for i in range(0, len(test), 128)]).numpy()
        sample = raw[test[:8]]
        expected = cnn(torch.from_numpy(upstream['_normalize_raw'](sample)).transpose(1, 2))
        preprocessing_error = float((expected - model(torch.from_numpy(sample))).abs().max())
    # Float32 reductions differ between NumPy and Torch, especially for the
    # frequency channel centered around 60 Hz with small variance. Verify class
    # predictions against all 7,500 released events as the second check below.
    if preprocessing_error > 2e-3:
        raise RuntimeError(f'Preprocessing mismatch: {preprocessing_error}')
    prediction = logits.argmax(axis=1)
    with np.load(ROOT / 'outputs_revision/paper_artifacts/per_seed_predictions.npz') as released:
        if not np.array_equal(labels[test], released['y_true_42']):
            raise RuntimeError('Test ordering differs from released artifacts.')
        agreement = float(np.mean(prediction == released['cnn_42']))
    if agreement < .999:
        raise RuntimeError(f'Checkpoint validation failed: prediction agreement={agreement}')
    normal_ids = train[labels[train] == 0]
    normals = raw[normal_ids]
    scale = normals.std(axis=(0, 1)).clip(1e-8)
    normal_features = np.sqrt((normals[:, :100] ** 2).mean(axis=1)) / scale
    rng = np.random.default_rng(args.seed)
    rows, maps = [], []
    for p, q in [(3, 5), (5, 3), (1, 2), (2, 1)]:
        for group, true_class in [('correct', p), ('confused', q)]:
            candidates = np.flatnonzero((prediction == p) & (labels[test] == true_class))
            chosen = rng.choice(candidates, min(args.events_per_group, len(candidates)), replace=False)
            for position in chosen:
                event_id = int(test[position])
                x = raw[event_id]
                feature = np.sqrt((x[:100] ** 2).mean(axis=0)) / scale
                match = int(np.argmin(((normal_features - feature) ** 2).sum(axis=1)))
                reference = normals[match]
                attr, residual, baseline_gap = integrated_gradients(model, torch.from_numpy(x[None]),
                    torch.from_numpy(reference[None]), p, q, args.steps)
                scores = attr.reshape(10, 50, 4).sum(axis=1).T.reshape(-1)
                positive = np.flatnonzero(scores > 0)
                ranked = positive[np.argsort(-scores[positive])]
                near_zero = np.argsort(np.abs(scores))
                curves = []
                for budget in settings['budgets']:
                    if len(ranked) < budget:
                        continue  # Never fill positive-support budgets with negative units.
                    ids = [ranked[:budget], near_zero[:budget]] + [rng.choice(40, budget, replace=False)
                                                                   for _ in range(args.random_repeats)]
                    changed = np.stack([replace_segments(x, reference, s) for s in ids])
                    with torch.no_grad():
                        drops = float(logits[position, p] - logits[position, q]) - gap(model, torch.from_numpy(changed), p, q).numpy()
                    curves.append(dict(budget=budget, top=float(drops[0]), near_zero=float(drops[1]),
                                       random=drops[2:].tolist(), top_minus_random=float(drops[0] - drops[2:].mean())))
                rows.append(dict(event_id=event_id, reference_id=int(normal_ids[match]), p=p, q=q,
                    group=group, available_in_group=len(candidates), logit_gap=float(logits[position,p]-logits[position,q]),
                    ig_completeness_residual=residual, ig_endpoint_gap=baseline_gap,
                    positive_units=len(positive), curves=curves))
                maps.append(scores.reshape(4, 10))
                print(f'event {event_id}: {p} vs {q}, {group}, IG residual {residual:.4g}', flush=True)
    summary = dict(pilot=True, accuracy=float(np.mean(prediction == labels[test])),
                   released_prediction_agreement=agreement, preprocessing_max_logit_error=preprocessing_error,
                   explained_events=len(rows), events=rows)
    (args.output / 'results.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    np.savez(args.output / 'attributions.npz', signed_grid=np.asarray(maps),
             event_ids=np.array([r['event_id'] for r in rows]))
    print(json.dumps({k:v for k,v in summary.items() if k != 'events'}, indent=2))


if __name__ == '__main__':
    main()

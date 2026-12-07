"""Run H1 on the first correctly classified main-pair event from the pilot.

python h1_single_sample.py
No event search or selection by intervention outcome is performed.
"""
import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from contrastive_xai import ROOT, RawModel, gap, integrated_gradients, replace_segments, upstream_definitions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--event-id', type=int, default=31715)
    parser.add_argument('--reference-id', type=int, default=40344)
    parser.add_argument('--steps', type=int, default=512)
    parser.add_argument('--repeats', type=int, default=200)
    parser.add_argument('--seed', type=int, default=20261108)
    parser.add_argument('--output', default='outputs_contrastive/h1_single_sample')
    args = parser.parse_args()
    if args.steps < 2 or args.repeats < 2:
        parser.error('steps and repeats must be >= 2')
    out = ROOT / args.output
    if out.exists():
        parser.error('Choose a new output directory to preserve the existing run.')
    upstream = upstream_definitions()
    checkpoint = ROOT / 'outputs_revision/checkpoints/1D-CNN_proposed_seed42.pt'
    with np.load(ROOT / 'data/clean/contrastive_dataset.npz') as data:
        if str(data['source_hash']) != hashlib.sha256((ROOT / 'rebuild_experiments.py').read_bytes()).hexdigest():
            raise RuntimeError('Cached data do not match generator source.')
        x = data['raw'][args.event_id]
        reference = data['raw'][args.reference_id]
        truth = int(data['labels'][args.event_id])
        if int(data['labels'][args.reference_id]) != 0:
            raise ValueError('Reference must be a Normal event.')
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    cnn = upstream['FaultCNN1D']()
    cnn.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    model = RawModel(cnn.eval()).eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(x[None]))[0].numpy()
    p = int(logits.argmax())
    if p not in (3, 5):
        raise ValueError('Sample prediction must belong to the main pair.')
    q = 5 if p == 3 else 3
    original = float(logits[p] - logits[q])
    out.mkdir(parents=True)
    log = dict(vars(args), timestamp_utc=datetime.now(timezone.utc).isoformat(),
        pilot=True, p=p, q=q, true_class=truth, budgets=[1, 2, 4, 8],
        selection='first correct main-pair event in previous seeded pilot, fixed before this run',
        reference='training Normal reference from previous pilot pre-event RMS matching',
        ranking='descending signed positive IG; near-zero by ascending absolute IG',
        random='uniform without replacement from all 40 units within each repeat',
        replacement='raw reference segments, then re-normalize entire event',
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    (out / 'decision_log.json').write_text(json.dumps(log, indent=2), encoding='utf-8')
    convergence = []
    prior = None
    for steps in sorted(set([args.steps // 2, args.steps])):
        attr, residual, endpoint_gap = integrated_gradients(model, torch.from_numpy(x[None]),
            torch.from_numpy(reference[None]), p, q, steps)
        scores = attr.reshape(10, 50, 4).sum(axis=1).T.reshape(-1)
        convergence.append(dict(steps=steps, completeness_residual=residual,
            relative_residual=abs(residual) / max(abs(endpoint_gap), 1e-8),
            grid_l1_change=None if prior is None else float(np.abs(scores-prior).sum())))
        prior = scores.copy()
        print('IG:', convergence[-1], flush=True)
    positives = np.flatnonzero(scores > 0)
    ranked = positives[np.argsort(-scores[positives])]
    near = np.argsort(np.abs(scores))
    rng = np.random.default_rng(args.seed)
    rows, draws = [], {}
    for k in log['budgets']:
        if len(ranked) < k:
            continue
        random_ids = [rng.choice(40, k, replace=False) for _ in range(args.repeats)]
        selections = [ranked[:k], near[:k]] + random_ids
        changed = np.stack([replace_segments(x, reference, s) for s in selections])
        with torch.no_grad():
            after = np.concatenate([gap(model, torch.from_numpy(changed[i:i+32]), p, q).numpy()
                                    for i in range(0, len(changed), 32)])
        delta = original - after
        random_delta = delta[2:]
        lo, hi = np.quantile(random_delta, [.025, .975])
        rows.append(dict(k=k, fraction=k/40, top_delta=float(delta[0]),
            random_mean=float(random_delta.mean()), random_p025=float(lo), random_p975=float(hi),
            near_zero_delta=float(delta[1]), top_minus_random=float(delta[0]-random_delta.mean()),
            top_after_F=float(after[0]), top_units=ranked[:k].tolist(), near_zero_units=near[:k].tolist()))
        draws[str(k)] = dict(delta=random_delta.tolist(), units=[s.tolist() for s in random_ids])
    result = dict(event_id=args.event_id, reference_id=args.reference_id,
        true_class=truth, p=p, q=q, original_F=original, positive_units=len(positives),
        convergence=convergence, rows=rows, random_draws=draws,
        interpretation='Single-event pilot; random band is a within-event replacement distribution, not a population confidence interval.')
    (out / 'results.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    fields = [key for key in rows[0] if not key.endswith('units')]
    with (out / 'results.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    np.savez(out / 'signals_and_ig.npz', raw=x, reference=reference, signed_ig=attr,
             signed_grid=scores.reshape(4, 10))
    fig, ax = plt.subplots(figsize=(9, 5.2), layout='constrained')
    counts = [0] + [r['k'] for r in rows]
    ax.plot(counts, [0]+[r['top_delta'] for r in rows], 'o-', label='Top signed-positive IG', color='#c2410c')
    ax.plot(counts, [0]+[r['random_mean'] for r in rows], 'o-', label=f'Random mean ({args.repeats} repeats)', color='#2563eb')
    ax.fill_between(counts, [0]+[r['random_p025'] for r in rows], [0]+[r['random_p975'] for r in rows],
                    color='#2563eb', alpha=.13, label='Random 2.5-97.5 percentiles')
    ax.plot(counts, [0]+[r['near_zero_delta'] for r in rows], 'o--', label='Near-zero IG', color='#64748b')
    ax.axhline(0, color='black', linewidth=.7)
    ax.set(xlabel='Number of replaced channel x 50-sample units (40 total)',
           ylabel='Gap decrease: F(original) - F(replaced)',
           title=f'H1 single-event pilot | event {args.event_id}\nP = Transient, Q = Under-frequency' if p == 3 else f'H1 single-event pilot | event {args.event_id}\nP = Under-frequency, Q = Transient', xticks=counts)
    ax.legend(fontsize=9)
    ax.grid(alpha=.15)
    fig.savefig(out / 'h1_replacement_curve.png', dpi=180)
    fig.savefig(out / 'h1_replacement_curve.pdf')
    plt.close(fig)
    fig, axes = plt.subplots(5, 1, figsize=(10, 8), layout='constrained')
    for c, name in enumerate(['Va (V)', 'Vb (V)', 'Vc (V)', 'Frequency (Hz)']):
        axes[c].plot(np.arange(500), x[:, c], linewidth=.8)
        axes[c].set(ylabel=name, xlim=(0, 500))
    grid = scores.reshape(4, 10)
    limit = max(float(abs(grid).max()), 1e-8)
    im = axes[4].imshow(grid, cmap='RdBu_r', vmin=-limit, vmax=limit,
        aspect='auto', extent=(0,500,3.5,-.5))
    axes[4].set(yticks=range(4), yticklabels=['Va','Vb','Vc','Freq'], xlabel='Time (nominal ms)')
    fig.colorbar(im, ax=axes[4], label='Signed IG')
    fig.suptitle(f'Test event {args.event_id} | P={p}, Q={q} | F={original:.3f}')
    fig.savefig(out / 'waveform_and_ig.png', dpi=160)
    plt.close(fig)
    print(json.dumps({k:v for k,v in result.items() if k != 'random_draws'}, indent=2))


if __name__ == '__main__':
    main()

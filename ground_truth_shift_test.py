#!/usr/bin/env python
"""
Ground-truth shift test: onset shift and strength change.

An independent check of IG, LIME and Occlusion that does NOT rely on the
replacement test.  Events are built from the benchmark's own generator
recipe with one controlled parameter changed at a time while the background
(offsets, noise realisation) is held fixed.  We then ask whether the
explanation follows the signal the generator injected.
Arms
  onset        Under-frequency (P=5) vs Transient (Q=3).  The frequency ramp is
               moved by one 50-sample window per step (onset 100,150,200,250;
               duration 150, depth 0.30 Hz).  Active units are the frequency
               channel windows that overlap [onset, onset+dur).
  strength_uf  Same pair, onset 150, duration 150, ramp depth 0.08 ... 0.55 Hz.
  strength_tr  Transient (P=3) vs Under-frequency (Q=5).  Swing amplitude
               0.3 ... 2.0 V (generator range), ramp fixed (the generator has
               no onset parameter for Transient, so no onset arm for it).

EXPECTATIONS (write these into the dated decision log BEFORE running)
  E1 Localisation: for Under-frequency events the top-ranked positive unit and
     most of the top-4 lie on the frequency channel inside the active windows
     (|A| = 3 of 40 units, so chance for top-4 precision is 7.5%).
  E2 Voltage channels carry little positive attribution for Under-frequency,
     because the generator injects no voltage change.
  E3 Shift tracking: the attribution centroid on the frequency channel moves
     by one window per 50-sample onset shift (slope 1.0 window/window).
  E4 Strength: we do NOT assume a stronger fault raises the class score
     monotonically.  We report Spearman(depth, F), Spearman(depth, positive
     attribution in active units, in logit units) and Spearman(F, that mass).
     (Absolute mass, not share: the share saturates near 1.)  For the Transient
     arm the mass is the positive attribution on the voltage channels.  The explanation is expected
     to follow the model score, not necessarily the physical strength.
  E5 Reference dependence: results are reported for two references,
     'matched' (the same event without the fault) and 'other' (an unrelated
     Normal event).  A method whose localisation collapses under 'other' is
     reference-dependent.  Events are used only where the model predicts P;
     the prediction rate per condition is reported.

Attribution sign convention (all methods): positive = supports P over Q, i.e.
a positive contribution to F = z_P - z_Q.  Grid: 4 channels x 10 windows.

Usage
  python ground_truth_shift_test.py --selftest
  python ground_truth_shift_test.py --repo /path/to/power-grid-fault-benchmark \
        --out results_shift --n-events 60
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

N, FS = 500, 1000
WIN, N_WIN, N_CH = 50, 10, 4
N_UNITS = N_CH * N_WIN
CH_FREQ = 3
CLS_T, CLS_UF = 3, 5


# --------------------------------------------------------------------------
# Events (mirrors rebuild_experiments.generate_event; parameters made explicit)
# --------------------------------------------------------------------------
def draw_background(rng):
    t = np.linspace(0, N / FS, N)
    v_noise = rng.uniform(1.5, 5.0)
    f_noise = rng.uniform(0.05, 0.20)
    off = rng.uniform(-4.0, 4.0, 3)
    f_off = rng.uniform(-0.05, 0.05)
    va = (120.0 + off[0]) * np.sin(2 * np.pi * 60 * t) + rng.normal(0, v_noise, N)
    vb = (120.0 + off[1]) * np.sin(2 * np.pi * 60 * t - 2 * np.pi / 3) + rng.normal(0, v_noise, N)
    vc = (120.0 + off[2]) * np.sin(2 * np.pi * 60 * t - 4 * np.pi / 3) + rng.normal(0, v_noise, N)
    fr = 60.0 + f_off + rng.normal(0, f_noise, N)
    return np.stack([va, vb, vc, fr], axis=1)


def normal_event(rng):
    """Class 0 branch of the generator."""
    x = draw_background(rng)
    t = np.linspace(0, N / FS, N)
    x[:, 0] += rng.uniform(0, 6.0) * np.sin(3 * 2 * np.pi * 60 * t)
    x[:, 0] += rng.uniform(0, 3.0) * np.sin(5 * 2 * np.pi * 60 * t)
    if rng.random() < 0.50:
        ph = int(rng.integers(0, 3))
        fl = int(rng.integers(0, N // 2))
        fd = min(int(rng.integers(15, 130)), N - fl)
        x[fl:fl + fd, ph] *= rng.uniform(0.88, 1.0)
    if rng.random() < 0.50:
        s2 = int(rng.integers(N // 5, N // 2))
        d2 = min(int(rng.integers(60, 240)), N - s2)
        x[s2:s2 + d2, 3] += np.linspace(0, -rng.uniform(0, 0.40), d2)
    if rng.random() < 0.35:
        sf = rng.uniform(0.3, 2.5)
        sa = rng.uniform(0.05, 0.80)
        ramp = np.clip(np.linspace(-0.5, 1.5, N), 0, 1)
        x[:, 0] += sa * np.sin(2 * np.pi * sf * t) * ramp
    return x


def uf_event(bg, onset, dur, depth):
    """Class 5 branch: frequency-only ramp, no voltage change."""
    x = bg.copy()
    x[onset:onset + dur, 3] += np.linspace(0, -depth, dur)
    return x


def transient_event(bg, sw_amp, sw_f=1.0, vb=0.65, vc=0.65, f_amp=0.12):
    """Class 3 branch: ramped oscillation on all phases and frequency."""
    t = np.linspace(0, N / FS, N)
    ramp = np.clip(np.linspace(-0.5, 1.5, N), 0, 1)
    swing = sw_amp * np.sin(2 * np.pi * sw_f * t)
    x = bg.copy()
    x[:, 0] += swing * ramp
    x[:, 1] += swing * ramp * vb
    x[:, 2] += swing * ramp * vc
    x[:, 3] += f_amp * np.sin(2 * np.pi * sw_f * t) * ramp
    return x


ARMS = {
    'onset': dict(P=CLS_UF, Q=CLS_T, conds=[
        dict(name=f'onset{o}', kind='uf', onset=o, dur=150, depth=0.30) for o in (100, 150, 200, 250)]),
    'strength_uf': dict(P=CLS_UF, Q=CLS_T, conds=[
        dict(name=f'depth{d:.2f}', kind='uf', onset=150, dur=150, depth=d)
        for d in (0.08, 0.15, 0.25, 0.35, 0.45, 0.55)]),
    'strength_tr': dict(P=CLS_T, Q=CLS_UF, conds=[
        dict(name=f'amp{a:.2f}', kind='tr', sw_amp=a) for a in (0.3, 0.75, 1.2, 1.6, 2.0)]),
}


def make_event(cond, bg):
    if cond['kind'] == 'uf':
        return uf_event(bg, cond['onset'], cond['dur'], cond['depth'])
    return transient_event(bg, cond['sw_amp'])


def active_mask(cond):
    """(4,10) boolean mask of generator-active units."""
    m = np.zeros((N_CH, N_WIN), bool)
    if cond['kind'] == 'uf':
        w0, w1 = cond['onset'] // WIN, (cond['onset'] + cond['dur'] - 1) // WIN
        m[CH_FREQ, w0:w1 + 1] = True
    else:
        m[:, 2:] = True  # ramp is non-zero from sample ~125 on
    return m


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
class TorchModel:
    """Released 1D-CNN.  Input is the RAW waveform (B,500,4); the benchmark's
    per-sample, per-channel standardisation is applied inside, so gradients,
    replacements and references all live in the raw domain."""

    def __init__(self, ckpt, chunk=1024):
        import torch
        import torch.nn as nn
        self.torch, self.chunk = torch, chunk

        class FaultCNN1D(nn.Module):  # copy of rebuild_experiments.FaultCNN1D
            def __init__(self, in_channels=4, num_classes=6):
                super().__init__()
                self.features = nn.Sequential(
                    nn.Conv1d(in_channels, 32, kernel_size=7, padding=3),
                    nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
                    nn.Conv1d(32, 64, kernel_size=5, padding=2),
                    nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
                    nn.Conv1d(64, 128, kernel_size=3, padding=1),
                    nn.BatchNorm1d(128), nn.ReLU())
                self.classifier = nn.Sequential(
                    nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                    nn.Linear(128, 256), nn.ReLU(), nn.Dropout(0.5),
                    nn.Linear(256, num_classes))

            def forward(self, x):
                return self.classifier(self.features(x))

        self.net = FaultCNN1D()
        self.net.load_state_dict(torch.load(ckpt, map_location='cpu'))
        self.net.eval()

    def _forward(self, x):
        mu = x.mean(1, keepdim=True)
        sd = x.std(1, unbiased=False, keepdim=True).clamp_min(1e-8)
        return self.net(((x - mu) / sd).permute(0, 2, 1))

    def logits(self, X):
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(X), self.chunk):
                out.append(self._forward(torch.as_tensor(X[i:i + self.chunk], dtype=torch.float32)).numpy())
        return np.concatenate(out)

    def F_and_grad(self, X, P, Q):
        torch = self.torch
        Fs, Gs = [], []
        for i in range(0, len(X), self.chunk):
            x = torch.as_tensor(X[i:i + self.chunk], dtype=torch.float32).clone().requires_grad_(True)
            z = self._forward(x)
            f = z[:, P] - z[:, Q]
            f.sum().backward()
            Fs.append(f.detach().numpy())
            Gs.append(x.grad.numpy())
        return np.concatenate(Fs), np.concatenate(Gs)


class DummyLinear:
    """Numpy stand-in used only by --selftest: F(P=5,Q=3) is linear in the
    frequency channel, so every attribution is known in closed form."""
    c = 0.05

    def logits(self, X):
        z = np.zeros((len(X), 6))
        z[:, 5] = 10.0 - self.c * (X[:, :, 3] - 60.0).sum(1)
        return z

    def F_and_grad(self, X, P, Q):
        z = self.logits(X)
        g = np.zeros_like(X)
        if (P, Q) == (5, 3):
            g[:, :, 3] = -self.c
        return z[:, P] - z[:, Q], g


def F_of(model, X, P, Q):
    z = model.logits(X)
    return z[:, P] - z[:, Q]


# --------------------------------------------------------------------------
# Explainers (all return an attribution grid (4,10); positive supports P)
# --------------------------------------------------------------------------
def to_units(a500x4):
    return a500x4.reshape(N_WIN, WIN, N_CH).sum(1).T


def ig_attr(model, x, ref, P, Q, steps):
    al = (np.arange(steps) + 0.5) / steps
    path = ref[None] + al[:, None, None] * (x - ref)[None]
    _, g = model.F_and_grad(path, P, Q)
    ig = (x - ref) * g.mean(0)
    fx = F_of(model, x[None], P, Q)[0]
    fr = F_of(model, ref[None], P, Q)[0]
    err = abs(ig.sum() - (fx - fr)) / max(abs(fx - fr), 1e-6)
    return to_units(ig), err


def occlusion_attr(model, x, ref, P, Q):
    X = np.repeat(x[None], N_UNITS, 0)
    for u in range(N_UNITS):
        c, w = divmod(u, N_WIN)
        X[u, w * WIN:(w + 1) * WIN, c] = ref[w * WIN:(w + 1) * WIN, c]
    f0 = F_of(model, x[None], P, Q)[0]
    return (f0 - F_of(model, X, P, Q)).reshape(N_CH, N_WIN)


def wridge(Z, y, w, alpha):
    Zc = np.hstack([np.ones((len(Z), 1)), Z])
    reg = alpha * np.eye(Zc.shape[1])
    reg[0, 0] = 0.0
    return np.linalg.solve(Zc.T @ (w[:, None] * Zc) + reg, Zc.T @ (w * y))


def lime_attr(model, x, ref, P, Q, rng, n_masks=1024, n_hold=256, repeats=3,
              alpha=0.1, kernel=0.25, max_remove=20):
    coefs, r2s = [], []
    for _ in range(repeats):
        n_rm = rng.integers(1, max_remove + 1, size=n_masks)
        rank = np.argsort(np.argsort(rng.random((n_masks, N_UNITS)), 1), 1)
        Z = (rank >= n_rm[:, None]).astype(float)           # 1 = keep unit
        M = np.repeat(Z.reshape(n_masks, N_CH, N_WIN), WIN, axis=2).transpose(0, 2, 1)
        X = ref[None] + M * (x - ref)[None]
        y = F_of(model, X, P, Q)
        w = np.exp(-((n_rm / N_UNITS) / kernel) ** 2)
        tr, ho = slice(0, n_masks - n_hold), slice(n_masks - n_hold, n_masks)
        beta = wridge(Z[tr], y[tr], w[tr], alpha)
        pred = beta[0] + Z[ho] @ beta[1:]
        ybar = np.average(y[ho], weights=w[ho])
        ss_tot = (w[ho] * (y[ho] - ybar) ** 2).sum()
        r2s.append(1 - (w[ho] * (y[ho] - pred) ** 2).sum() / ss_tot if ss_tot > 1e-12 else np.nan)
        coefs.append(beta[1:])
    return np.mean(coefs, 0).reshape(N_CH, N_WIN), float(np.nanmean(r2s))


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def grid_metrics(A, mask):
    pos = np.clip(A, 0, None)
    tot = pos.sum()
    flat = A.ravel()
    top1 = int(np.argmax(flat))
    top4 = np.argsort(-flat)[:4]
    fpos = pos[CH_FREQ]
    return dict(
        hit1=float(mask.ravel()[top1]) if flat[top1] > 0 else np.nan,
        prec4=float(mask.ravel()[top4].mean()),
        mass_in=float(pos[mask].sum() / tot) if tot > 0 else np.nan,
        volt_share=float(pos[:3].sum() / tot) if tot > 0 else np.nan,
        centroid=float((fpos * np.arange(N_WIN)).sum() / fpos.sum()) if fpos.sum() > 0 else np.nan,
        pos_mass=float(tot),
        mass_abs=float(pos[mask].sum()),       # logit units inside active units
        volt_abs=float(pos[:3].sum()))         # logit units on voltage channels


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 3:
        return np.nan
    ra, rb = np.argsort(np.argsort(a[ok])), np.argsort(np.argsort(b[ok]))
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def boot_ci(vals, B, rng):
    v = np.asarray(vals, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan, 0
    idx = rng.integers(0, len(v), size=(B, len(v)))
    m = v[idx].mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), len(v)


# --------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------
def run(model, args):
    rows = []
    t0 = time.time()
    for i in range(args.n_events):
        rng = np.random.default_rng(args.seed * 100003 + i)
        bg = draw_background(rng)
        refs = {'matched': bg, 'other': normal_event(rng)}
        for arm in args.arms:
            P, Q, conds = ARMS[arm]['P'], ARMS[arm]['Q'], ARMS[arm]['conds']
            xs = [make_event(c, bg) for c in conds]
            logit = model.logits(np.stack(xs))
            for k, (c, x) in enumerate(zip(conds, xs)):
                pred = int(np.argmax(logit[k]))
                F = float(logit[k, P] - logit[k, Q])
                base = dict(arm=arm, cond=c['name'], event=i, pred=pred, pred_ok=int(pred == P), F=F)
                if arm == 'strength_uf':
                    base['level'] = c['depth']
                elif arm == 'strength_tr':
                    base['level'] = c['sw_amp']
                elif arm == 'onset':
                    base['level'] = c['onset']
                for rname, ref in refs.items():
                    if pred != P:
                        rows.append(dict(base, ref=rname, method='-'))
                        continue
                    mask = active_mask(c)
                    erng = np.random.default_rng(args.seed * 7919 + i * 131 + k)
                    ig, ig_err = ig_attr(model, x, ref, P, Q, args.steps)
                    oc = occlusion_attr(model, x, ref, P, Q)
                    li, r2 = lime_attr(model, x, ref, P, Q, erng, n_masks=args.lime_masks)
                    for mname, A, diag in (('IG', ig, dict(ig_comp_err=ig_err)),
                                           ('Occlusion', oc, {}),
                                           ('LIME', li, dict(lime_r2=r2))):
                        rows.append(dict(base, ref=rname, method=mname, **grid_metrics(A, mask), **diag))
        if (i + 1) % 5 == 0 or i + 1 == args.n_events:
            print(f'  event {i + 1}/{args.n_events}  ({time.time() - t0:.0f}s)', flush=True)
    return rows


def summarise(rows, args):
    rng = np.random.default_rng(12345)
    B = args.bootstrap
    out = {'conditions': [], 'slopes': [], 'strength': []}
    keys = sorted({(r['arm'], r['cond'], r['ref'], r['method']) for r in rows if r['method'] != '-'})
    for arm, cond, ref, method in keys:
        sel = [r for r in rows if (r['arm'], r['cond'], r['ref'], r['method']) == (arm, cond, ref, method)]
        n_all = len({r['event'] for r in rows if r['arm'] == arm and r['cond'] == cond and r['ref'] == ref})
        rec = dict(arm=arm, cond=cond, ref=ref, method=method, n_pred_ok=len(sel), n_events=n_all,
                   pred_rate=len(sel) / n_all if n_all else np.nan)
        for m in ('hit1', 'prec4', 'mass_in', 'volt_share', 'centroid'):
            mean, lo, hi, n = boot_ci([r[m] for r in sel], B, rng)
            rec.update({m: mean, m + '_lo': lo, m + '_hi': hi})
        for d in ('ig_comp_err', 'lime_r2'):
            v = [r[d] for r in sel if d in r]
            if v:
                rec[d] = float(np.nanmean(v))
        out['conditions'].append(rec)

    # E3: centroid slope across onsets
    if 'onset' in args.arms:
        onsets = [c['onset'] for c in ARMS['onset']['conds']]
        for ref in ('matched', 'other'):
            for method in ('IG', 'LIME', 'Occlusion'):
                slopes = []
                for i in range(args.n_events):
                    pts = [(o // WIN, r['centroid']) for o in onsets for r in rows
                           if r['arm'] == 'onset' and r['event'] == i and r['ref'] == ref and
                           r['method'] == method and r['cond'] == f'onset{o}' and not np.isnan(r['centroid'])]
                    if len(pts) >= 3:
                        slopes.append(np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)[0])
                mean, lo, hi, n = boot_ci(slopes, B, rng)
                out['slopes'].append(dict(ref=ref, method=method, slope=mean, lo=lo, hi=hi, n_events=n))

    # E4: strength Spearman correlations per event
    for arm in ('strength_uf', 'strength_tr'):
        if arm not in args.arms:
            continue
        mcol = 'mass_abs' if arm == 'strength_uf' else 'volt_abs'
        for ref in ('matched', 'other'):
            for method in ('IG', 'LIME', 'Occlusion'):
                rho_dm, rho_fm = [], []
                for i in range(args.n_events):
                    sel = [r for r in rows if r['arm'] == arm and r['event'] == i and r['ref'] == ref and r['method'] == method]
                    rho_dm.append(spearman([r['level'] for r in sel], [r[mcol] for r in sel]))
                    rho_fm.append(spearman([r['F'] for r in sel], [r[mcol] for r in sel]))
                a, lo, hi, n = boot_ci(rho_dm, B, rng)
                b, lo2, hi2, n2 = boot_ci(rho_fm, B, rng)
                out['strength'].append(dict(arm=arm, ref=ref, method=method, metric=mcol,
                                            rho_level_metric=a, lo=lo, hi=hi, n=n,
                                            rho_F_metric=b, lo_F=lo2, hi_F=hi2))
        # model-only: Spearman(level, F) per event (independent of method / reference)
        rho_lf = []
        for i in range(args.n_events):
            sel = [r for r in rows if r['arm'] == arm and r['event'] == i and r['ref'] == 'matched' and r['method'] in ('IG', '-')]
            seen, lv, fv = set(), [], []
            for r in sel:
                if r['cond'] not in seen:
                    seen.add(r['cond']); lv.append(r['level']); fv.append(r['F'])
            rho_lf.append(spearman(lv, fv))
        a, lo, hi, n = boot_ci(rho_lf, B, rng)
        out['strength'].append(dict(arm=arm, ref='-', method='model', metric='F',
                                    rho_level_metric=a, lo=lo, hi=hi, n=n))
    return out


def write_csv(path, rows):
    cols = sorted({k for r in rows for k in r})
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def plot(summary, out):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception:
        return
    conds = [r for r in summary['conditions'] if r['arm'] == 'onset']
    if not conds:
        return
    fig, ax = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
    colors = {'IG': '#c2410c', 'LIME': '#2563eb', 'Occlusion': '#15803d'}
    for j, ref in enumerate(('matched', 'other')):
        for method, col in colors.items():
            pts = sorted([(int(r['cond'][5:]), r) for r in conds if r['ref'] == ref and r['method'] == method])
            if not pts:
                continue
            x = [p[0] for p in pts]
            for i, (m, lab) in enumerate((('mass_in', 'Share of positive attribution in active units'),
                                          ('centroid', 'Attribution centroid (window index)'))):
                y = [p[1][m] for p in pts]
                lo = [p[1][m + '_lo'] for p in pts]
                hi = [p[1][m + '_hi'] for p in pts]
                ax[i, j].errorbar(x, y, yerr=[np.array(y) - np.array(lo), np.array(hi) - np.array(y)],
                                  marker='o', color=col, label=method, capsize=3)
                ax[i, j].set_ylabel(lab, fontsize=8)
        ax[0, j].set_title(f'reference: {ref}')
        ax[0, j].set_ylim(0, 1.05)
        ax[1, j].set_xlabel('Ramp onset (sample)')
    # centre of the three active windows; the ramp grows along the interval, so the
    # attribution centroid sits a constant offset to the right of this line.  What
    # matters is that the slope matches (one window per 50 samples).
    for j in range(2):
        xs = np.array([100, 150, 200, 250])
        ax[1, j].plot(xs, xs / WIN + 1, 'k--', lw=1, label='centre of active windows')
    ax[1, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=200)


def print_summary(s):
    print('\n=== Onset / strength conditions (mean [95% CI]) ===')
    for r in s['conditions']:
        print(f"{r['arm']:<12}{r['cond']:<10}{r['ref']:<8}{r['method']:<10}"
              f"pred_ok={r['pred_rate']:.2f}  hit1={r['hit1']:.2f}  prec4={r['prec4']:.2f}  "
              f"mass_in={r['mass_in']:.2f} [{r['mass_in_lo']:.2f},{r['mass_in_hi']:.2f}]  "
              f"volt={r['volt_share']:.2f}")
    print('\n=== E3 centroid slope (windows per window; ground truth = 1.0) ===')
    for r in s['slopes']:
        print(f"{r['ref']:<8}{r['method']:<10}slope={r['slope']:.2f} [{r['lo']:.2f},{r['hi']:.2f}] n={r['n_events']}")
    print('\n=== E4 strength Spearman ===')
    for r in s['strength']:
        print(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=str, default='.')
    ap.add_argument('--ckpt', type=str, default=None)
    ap.add_argument('--out', type=str, default='results_shift')
    ap.add_argument('--n-events', type=int, default=60)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--steps', type=int, default=512)
    ap.add_argument('--lime-masks', type=int, default=1024)
    ap.add_argument('--bootstrap', type=int, default=5000)
    ap.add_argument('--arms', nargs='+', default=['onset', 'strength_uf', 'strength_tr'], choices=list(ARMS))
    ap.add_argument('--selftest', action='store_true')
    args = ap.parse_args()

    if args.selftest:
        args.n_events, args.steps, args.lime_masks, args.bootstrap = 8, 64, 1024, 500
        model = DummyLinear()
    else:
        ck = args.ckpt or str(Path(args.repo) / 'models' / 'checkpoints' / '1D-CNN_proposed_seed42.pt')
        model = TorchModel(ck)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = run(model, args)
    summary = summarise(rows, args)
    write_csv(out / 'records.csv', rows)
    write_csv(out / 'summary_conditions.csv', summary['conditions'])
    json.dump(dict(config=vars(args), slopes=summary['slopes'], strength=summary['strength']),
              open(out / 'summary.json', 'w'), indent=2, default=float)
    plot(summary, out / 'onset_tracking.png')
    print_summary(summary)

    if args.selftest:
        cond = {(r['arm'], r['cond'], r['ref'], r['method']): r for r in summary['conditions']}
        sl = {(r['ref'], r['method']): r for r in summary['slopes']}
        for m in ('IG', 'Occlusion', 'LIME'):
            r = cond[('onset', 'onset150', 'matched', m)]
            assert r['hit1'] == 1.0 and r['mass_in'] > 0.99 and r['volt_share'] < 0.01, (m, r)
            assert abs(sl[('matched', m)]['slope'] - 1.0) < 0.05, (m, sl[('matched', m)])
        assert cond[('onset', 'onset150', 'matched', 'IG')]['ig_comp_err'] < 1e-6
        assert cond[('onset', 'onset150', 'matched', 'LIME')]['lime_r2'] > 0.99
        assert cond[('onset', 'onset150', 'other', 'IG')]['mass_in'] < 0.99   # reference dependence is detectable
        assert not [r for r in summary['conditions'] if r['arm'] == 'strength_tr']  # dummy never predicts Transient
        st = {(r['arm'], r['ref'], r['method']): r for r in summary['strength']}
        for m in ('IG', 'Occlusion'):   # linear model: attribution magnitude must track depth exactly
            assert st[('strength_uf', 'matched', m)]['rho_level_metric'] > 0.99, st[('strength_uf', 'matched', m)]
        print('\nSELFTEST PASSED')


if __name__ == '__main__':
    sys.exit(main())

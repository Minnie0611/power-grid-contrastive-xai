"""Fixed stratified 10% test-set sample; contrastive H1, with event bootstrap."""
import csv
import hashlib
import json
import time
import sys
from datetime import datetime, timezone

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.model_selection import train_test_split

from contrastive_xai import ROOT, RawModel, gap, integrated_gradients, replace_segments, upstream_definitions

OUT = ROOT / 'outputs_contrastive/h1_test10pct'
SEED = 20261109
BUDGETS = [1, 2, 4, 8]


def bootstrap(values, seed):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(len(values), size=(5000, len(values)))].mean(axis=1)
    return [float(v) for v in np.quantile(means, [.025, .975])]


def main():
    resume = '--resume' in sys.argv
    if OUT.exists() and not resume:
        raise RuntimeError('Output exists; preserve this run.')
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    upstream = upstream_definitions()
    with np.load(ROOT / 'data/clean/contrastive_dataset.npz') as data:
        source_hash = hashlib.sha256((ROOT / 'rebuild_experiments.py').read_bytes()).hexdigest()
        if str(data['source_hash']) != source_hash:
            raise RuntimeError('Cache/source mismatch')
        raw, labels = data['raw'], data['labels']
    train_val, test = train_test_split(np.arange(len(labels)), test_size=.15, random_state=42, stratify=labels)
    train, _ = train_test_split(train_val, test_size=.176, random_state=42, stratify=labels[train_val])
    sample, _ = train_test_split(test, train_size=750, random_state=SEED, stratify=labels[test])
    checkpoint = ROOT / 'outputs_revision/checkpoints/1D-CNN_proposed_seed42.pt'
    OUT.mkdir(parents=True, exist_ok=resume)
    protocol = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), seed=SEED,
        sample_size=750, denominator='7500 independent test events, 10%, stratified by true label',
        selected_ids=sample.tolist(), main_pair=[3,5], control_pair=[1,2],
        eligibility='true and predicted label both in the pair; correct and confused reported separately',
        steps=512, random_repeats=100, budgets=BUDGETS,
        reference='nearest training Normal by pre-event channel RMS, scaled by training Normal SD',
        intervention='replace raw channel-window segments with same reference; re-normalize',
        ranking='positive signed IG only; near-zero ascending absolute signed IG',
        bootstrap='5000 resamples of events, percentile 95% CI of mean paired difference',
        primary='main pair k=4 mean(top delta - random mean delta), pooled exploratory plus separate groups',
        convergence_flag='abs residual > max(0.05, 0.01*abs endpoint gap); retain flagged events and report sensitivity',
        scope='IG H1 only, follow-up after viewing single-event pilot; not preregistered confirmatory evidence',
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(), generator_sha256=source_hash)
    if resume:
        saved = json.loads((OUT / 'decision_log.json').read_text(encoding='utf-8'))
        for key in ['seed','selected_ids','steps','random_repeats','budgets','checkpoint_sha256','generator_sha256']:
            if saved[key] != protocol[key]:
                raise RuntimeError(f'Resume protocol mismatch: {key}')
    else:
        (OUT / 'decision_log.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    cnn = upstream['FaultCNN1D']()
    cnn.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    model = RawModel(cnn.eval()).eval()
    with torch.no_grad():
        logits = torch.cat([model(torch.from_numpy(raw[sample[i:i+64]])) for i in range(0,750,64)]).numpy()
    prediction = logits.argmax(1)
    with np.load(ROOT / 'outputs_revision/paper_artifacts/per_seed_predictions.npz') as released:
        released_lookup = dict(zip(test.tolist(), released['cnn_42'].tolist()))
    normal_ids = train[labels[train] == 0]
    normals = raw[normal_ids]
    scale = normals.std(axis=(0,1)).clip(1e-8)
    features = np.sqrt((normals[:,:100]**2).mean(axis=1)) / scale
    eligible = [(i, 'main' if p in (3,5) else 'control') for i,p in enumerate(prediction)
                if (p in (3,5) and labels[sample[i]] in (3,5))
                or (p in (1,2) and labels[sample[i]] in (1,2))]
    coverage = dict(sampled=750, class_counts=np.bincount(labels[sample],minlength=6).tolist(),
        accuracy=float(np.mean(prediction == labels[sample])),
        released_disagreements=sum(int(prediction[i]) != released_lookup[int(v)] for i,v in enumerate(sample)),
        main_eligible=sum(pair=='main' for _,pair in eligible),
        control_eligible=sum(pair=='control' for _,pair in eligible),
        excluded=750-len(eligible))
    (OUT / 'coverage.json').write_text(json.dumps(coverage,indent=2),encoding='utf-8')
    print('COVERAGE',json.dumps(coverage),flush=True)
    start = time.time()
    records=[json.loads(line) for line in (OUT/'events.jsonl').read_text(encoding='utf-8').splitlines()] if resume else []
    completed={r['event_id'] for r in records}
    for count,(i,pair) in enumerate(eligible,1):
        event_id=int(sample[i]); p=int(prediction[i]); q=({3:5,5:3,1:2,2:1})[p]
        if event_id in completed:
            continue
        x=raw[event_id]
        feature=np.sqrt((x[:100]**2).mean(axis=0))/scale
        match=int(np.argmin(((features-feature)**2).sum(axis=1)))
        reference=normals[match]
        attr,residual,endpoint=integrated_gradients(model,torch.from_numpy(x[None]),torch.from_numpy(reference[None]),p,q,512)
        scores=attr.reshape(10,50,4).sum(axis=1).T.reshape(-1)
        positive=np.flatnonzero(scores>0)
        top=positive[np.argsort(-scores[positive])]; near=np.argsort(abs(scores))
        original=float(logits[i,p]-logits[i,q])
        rng=np.random.default_rng(np.random.SeedSequence([SEED,event_id]))
        record=dict(event_id=event_id,pair=pair,p=p,q=q,truth=int(labels[event_id]),
            group='correct' if labels[event_id]==p else 'confused',reference_id=int(normal_ids[match]),
            original_F=original,residual=residual,endpoint_gap=endpoint,
            convergence_flag=abs(residual)>max(.05,.01*abs(endpoint)),positive_units=len(positive),
            signed_grid=scores.tolist(),budgets=[])
        for k in BUDGETS:
            if len(top)<k:
                continue
            draws=[rng.choice(40,k,replace=False) for _ in range(100)]
            ids=[top[:k],near[:k]]+draws
            changed=np.stack([replace_segments(x,reference,s) for s in ids])
            with torch.no_grad():
                after=np.concatenate([gap(model,torch.from_numpy(changed[j:j+32]),p,q).numpy()
                                      for j in range(0,len(changed),32)])
            delta=original-after
            record['budgets'].append(dict(k=k,top=float(delta[0]),near_zero=float(delta[1]),
                random_mean=float(delta[2:].mean()),random_deltas=delta[2:].tolist(),
                paired_difference=float(delta[0]-delta[2:].mean()),top_units=top[:k].tolist(),near_units=near[:k].tolist()))
        records.append(record)
        # WPS cloud sync may briefly lock files; retry the open without rerunning
        # or changing any event, seed, ranking or replacement selection.
        for attempt in range(30):
            try:
                with (OUT/'events.jsonl').open('a',encoding='utf-8') as f:
                    f.write(json.dumps(record)+'\n')
                break
            except PermissionError:
                if attempt==29: raise
                time.sleep(1)
        if count%10==0 or count==1 or count==len(eligible):
            print(f'PROGRESS {count}/{len(eligible)} elapsed={time.time()-start:.0f}s',flush=True)
    summaries=[]
    for pair in ['main','control']:
        for group in ['all','correct','confused','p3','p5','convergence_pass']:
            subset=[r for r in records if r['pair']==pair and
                    (group=='all' or r['group']==group or group==f"p{r['p']}" or
                     (group=='convergence_pass' and not r['convergence_flag']))]
            for k in BUDGETS:
                b=[next(v for v in r['budgets'] if v['k']==k) for r in subset if any(v['k']==k for v in r['budgets'])]
                if not b: continue
                differences=[v['paired_difference'] for v in b]
                summaries.append(dict(pair=pair,group=group,k=k,n=len(b),
                    top_mean=float(np.mean([v['top'] for v in b])),random_mean=float(np.mean([v['random_mean'] for v in b])),
                    near_zero_mean=float(np.mean([v['near_zero'] for v in b])),
                    mean_difference=float(np.mean(differences)),ci95=bootstrap(differences,SEED+k),
                    win_rate=float(np.mean(np.asarray(differences)>0))))
    output=dict(coverage=coverage,explained=len(records),flagged=sum(r['convergence_flag'] for r in records),
        elapsed_seconds=time.time()-start,summaries=summaries)
    (OUT/'summary.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    with (OUT/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(summaries[0]))
        writer.writeheader();writer.writerows(summaries)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    for ax,group,title in zip(axes,['all','correct'],['All eligible main-pair events','Correct predictions only']):
        rows=[s for s in summaries if s['pair']=='main' and s['group']==group]
        ks=[s['k'] for s in rows]
        for key,label,color in [('top_mean','Top positive IG','#c2410c'),('random_mean','Random (100 repeats/event)','#2563eb'),('near_zero_mean','Near-zero IG','#64748b')]:
            ax.plot(ks,[s[key] for s in rows],'o-',label=label,color=color)
        ax.set(title=f"{title} (n={rows[0]['n']})",xlabel='Replaced units (out of 40)',ylabel='Mean decrease in P-vs-Q logit gap',xticks=BUDGETS)
        ax.axhline(0,color='black',lw=.6);ax.grid(alpha=.15);ax.legend(fontsize=8)
    fig.savefig(OUT/'h1_batch_curve.png',dpi=180);plt.close(fig)
    print('FINAL',json.dumps(output),flush=True)


if __name__=='__main__':
    main()

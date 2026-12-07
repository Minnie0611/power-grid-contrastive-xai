"""Empirical signal plausibility and numerical checks beyond outcome metrics.

These are descriptive diagnostics, not a learned OOD detector or physics proof.
The envelope is fixed to training-data 0.5/99.5 percentiles before inspecting
modified-input feature values. No attribution settings are changed.
"""
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from xai_methods import METHODS, masked_signals, positive_top
from xai_study import ROOT, OUT, SEED, read, save

FEATURES=['Va_RMS','Vb_RMS','Vc_RMS','frequency_min','frequency_max',
          'frequency_sd','voltage_boundary_jump_scaled','frequency_boundary_jump_scaled']


def features(raw):
    raw=np.asarray(raw);scale=raw.std(1).clip(1e-8)
    boundaries=np.arange(50,500,50)
    jumps=abs(raw[:,boundaries]-raw[:,boundaries-1])/scale[:,None,:]
    return np.column_stack([np.sqrt((raw[:,:,:3]**2).mean(1)),raw[:,:,3].min(1),
        raw[:,:,3].max(1),raw[:,:,3].std(1),jumps[:,:,:3].max((1,2)),jumps[:,:,3].max(1)])


def main():
    protocol=read(OUT/'protocol.json')
    with np.load(ROOT/'data/clean/contrastive_dataset.npz') as data:raw,labels=data['raw'],data['labels']
    tv,test=train_test_split(np.arange(len(labels)),test_size=.15,random_state=42,stratify=labels)
    train,_=train_test_split(tv,test_size=.176,random_state=42,stratify=labels[tv])
    train_features=np.concatenate([features(raw[train[i:i+256]]) for i in range(0,len(train),256)])
    low,high=np.quantile(train_features,[.005,.995],axis=0)
    save(OUT/'plausibility_protocol.json',dict(features=FEATURES,training_events=len(train),
        quantiles=[.005,.995],low=low.tolist(),high=high.tolist(),
        comparison='Same training-only envelope for original, Top, near-zero and random inputs; any-feature violations reported',
        caveat='A finite feature envelope is neither an OOD test nor a guarantee of physical realism.'))
    def flags(signals):
        f=features(signals)
        return ((f<low)|(f>high)).any(1)
    baseline_flags=flags(raw[np.asarray(protocol['sample_ids'])])
    rows=[]
    for event in protocol['explanation_events']:
        path=OUT/'clean'/f"{event['event_id']}.json"
        if not path.exists():raise RuntimeError('Finish clean explanations first')
        record=read(path);x=raw[event['event_id']];reference=raw[event['references'][0]]
        rng=np.random.default_rng(SEED+event['event_id']*10+500000)
        random_masks=np.ones((100,40))
        for mask in random_masks:mask[rng.choice(40,4,replace=False)]=0
        random_flags=flags(masked_signals(x,reference,random_masks))
        for method in METHODS:
            scores=np.asarray(record['maps'][method]);top=positive_top(scores,4)
            if len(top)<4:continue
            near=np.argsort(abs(scores),kind='stable')[:4]
            masks=np.ones((2,40));masks[0,top]=0;masks[1,near]=0
            modified=flags(masked_signals(x,reference,masks))
            rows.append(dict(event_id=event['event_id'],pair=event['pair'],method=method,
                original_flag=bool(flags(x[None])[0]),top_flag=bool(modified[0]),near_flag=bool(modified[1]),
                random_flag_fraction=float(random_flags.mean())))
    summaries=[]
    for pair in ['main','control']:
        for method in METHODS:
            selected=[r for r in rows if r['pair']==pair and r['method']==method]
            summaries.append(dict(pair=pair,method=method,n=len(selected),
                **{key:float(np.mean([r[key] for r in selected])) for key in ['original_flag','top_flag','near_flag','random_flag_fraction']}))
    save(OUT/'plausibility.json',dict(all_sample_original_flag_rate=float(baseline_flags.mean()),
        summaries=summaries,events=rows))
    print('PLAUSIBILITY COMPLETE',json.dumps(summaries),flush=True)


if __name__=='__main__':main()

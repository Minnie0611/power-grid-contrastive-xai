"""Resumable complete proposal study on the previously fixed 10% test sample.

python xai_study.py --stage prepare|clean|noise|reference|simulator|all
See protocol.json and physics_expectations.json in the output directory.
"""
import argparse
import hashlib
import itertools
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from contrastive_xai import ROOT, upstream_definitions
from xai_methods import (METHODS, ExactRawModel, compare_maps, explain, faithfulness,
    ig, instrumented_generator, positive_top, predict)

OUT=ROOT/'outputs_contrastive/full_comparison'
SEED=20261122
NAMES=['Normal','SLG Fault','3-Phase Fault','Transient','Harmonic','Under-Freq']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    for attempt in range(30):
        try:
            temporary.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
            os.replace(temporary,path)
            return
        except PermissionError:
            if attempt==29: raise
            time.sleep(.5)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def context():
    torch.set_num_threads(4);torch.manual_seed(SEED)
    up=upstream_definitions()
    with np.load(ROOT/'data/clean/contrastive_dataset.npz') as data:
        if str(data['source_hash'])!=sha(ROOT/'rebuild_experiments.py'):
            raise RuntimeError('Dataset source mismatch')
        raw,labels=data['raw'],data['labels']
    tv,test=train_test_split(np.arange(len(labels)),test_size=.15,random_state=42,stratify=labels)
    train,_=train_test_split(tv,test_size=.176,random_state=42,stratify=labels[tv])
    sample=np.asarray(read(ROOT/'outputs_contrastive/h1_test10pct/decision_log.json')['selected_ids'])
    ckpt=ROOT/'outputs_revision/checkpoints/1D-CNN_proposed_seed42.pt'
    cnn=up['FaultCNN1D']();cnn.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True))
    model=ExactRawModel(cnn)
    normal_ids=train[labels[train]==0]
    normals=raw[normal_ids]
    # Reference matching is fitted only on training data.
    normal_scale=normals.std(axis=(0,1)).clip(1e-8)
    features=np.sqrt((normals[:,:100]**2).mean(axis=1))/normal_scale
    # Noise scale removes the 60 Hz voltage carrier; estimated from first
    # differences in training Normal data. Units remain V and Hz respectively.
    noise_scale=np.median(np.std(np.diff(normals[:,:100],axis=1),axis=1)/np.sqrt(2),axis=0)
    # Voltage differences contain the carrier: fit/remove the 60 Hz sine first.
    t=np.linspace(0,.5,500)[:100]
    design=np.stack([np.sin(2*np.pi*60*t),np.cos(2*np.pi*60*t),np.ones(100)],axis=1)
    coefficients=np.linalg.lstsq(design,normals[:,:100,:].transpose(1,0,2).reshape(100,-1),rcond=None)[0]
    residual=normals[:,:100,:].transpose(1,0,2).reshape(100,-1)-design@coefficients
    residual=residual.reshape(100,len(normals),4).transpose(1,0,2)
    noise_scale=np.median(residual.std(axis=1),axis=0).astype(np.float32)
    logits=predict(model,raw[sample]);pred=logits.argmax(1)
    events=[]
    for i,event in enumerate(sample):
        p=int(pred[i]);truth=int(labels[event])
        if p in (3,5) and truth in (3,5): pair='main';q=5 if p==3 else 3
        elif p in (1,2) and truth in (1,2): pair='control';q=2 if p==1 else 1
        else:continue
        x=raw[event];feature=np.sqrt((x[:100]**2).mean(0))/normal_scale
        order=np.argsort(((features-feature)**2).sum(1),kind='stable')[:3]
        events.append(dict(event_id=int(event),position=i,p=p,q=q,truth=truth,pair=pair,
            group='correct' if p==truth else 'confused',references=normal_ids[order].tolist(),
            original_F=float(logits[i,p]-logits[i,q])))
    return dict(up=up,raw=raw,labels=labels,test=test,train=train,sample=sample,
                model=model,events=events,logits=logits,pred=pred,
                noise_scale=noise_scale,normal_scale=normal_scale,checkpoint=ckpt)


def prepare(ctx):
    OUT.mkdir(parents=True,exist_ok=True)
    expectations=dict(recorded_before_new_formal_attributions=True,
        scope='generator-grounded synthetic consistency; no claim of utility validation',
        sources=[dict(title='ABB REC615/RER615 Technical Manual, frequency load shedding',
            url='https://techdoc.relays.protection-control.abb/r/REC615-and-RER615-Technical-Manual/2.0/en-US/Application?contentId=dBaWLPYCbMA~0uwh6ouqBg',
            implication='Generation/load imbalance changes frequency. Does not establish frequency-only real disturbances.'),
            dict(title='SEL: Power-Swing Detection Logic for Systems With Low Inertia',
            url='https://cms-cdn.selinc.com/assets/Literature/Publications/Technical%20Papers/7142_PowerSwing_BK_20230914_Web.pdf?v=20250128-012342',
            implication='Power swings involve evolving voltage/angle and slip-frequency relationships. Does not validate this additive waveform generator.'),
            dict(title='Upstream generator',path='rebuild_experiments.py',sha256=sha(ROOT/'rebuild_experiments.py'))],
        expectations={
            'Transient':dict(channels=[0,1,2,3],time='ramp clip(linspace(-.5,1.5)), active from sample 125; fs_idx unused',
                expected='all channels can contribute; no equal-contribution requirement'),
            'Under-Freq':dict(channels=[3],time='only actual fs_idx..fs_idx+dur frequency ramp',
                expected='frequency perturbation support; voltage absence can legitimately distinguish foil Transient'),
            'SLG Fault':dict(channels=[0,3],time='actual fault window',expected='Va sag and small frequency drop'),
            '3-Phase Fault':dict(channels=[0,1,2,3],time='actual fault window',expected='balanced voltage sag and frequency drop')},
        tests=['absolute-attribution and positive-attribution mass in generator-active units, normalized for mask size',
               'channel contribution shares and pre-event mass by true class, correct/confused separate',
               'controlled onset shift: compare attribution centroid shift to known effect-energy centroid shift',
               'controlled amplitude: model score and attribution changes; do not assume monotonic score'],
        caveats=['contrastive evidence can include absence of foil features',
                 'coarse 50-sample support masks are descriptive, not unique correct attribution targets',
                 'normalization couples all time samples',
                 'transient amplitude is an additive low-frequency term, not a solved transient-stability system',
                 'Under-Freq comment says load loss, but real load loss normally raises frequency; use generation deficit/load increase interpretation'])
    protocol=dict(version=1,seed=SEED,created_utc=datetime.now(timezone.utc).isoformat(),
        sample_ids=ctx['sample'].tolist(),sample_rule='same stratified 750/7500 held-out events as H1 follow-up',
        explanation_events=ctx['events'],target='predicted P minus fixed-pair Q pre-softmax logit gap',
        methods=list(METHODS),grid=[4,10],budgets=[1,2,4,8],primary_budget=4,
        reference='nearest training Normal by pre-event RMS with training channel scales; fixed under noise',
        ig=dict(steps=512,convergence_steps=1024,flag='abs residual > max(.05,.01*abs endpoint gap)'),
        lime=dict(samples=1024,holdout=256,repeats=3,mask='uniform deletion count 1..40, random units; all-on anchor',
                  kernel='exp(-mean(1-mask)/.35^2)',ridge_alpha=.1,poor_fit_holdout_r2=.5),
        occlusion=dict(window=50,stride=50,reference_segments=True),
        random_replacements=100,bootstrap_event_resamples=5000,
        noise=dict(levels={'low':.25,'medium':.5,'high':1.0},repeats=3,
                   scale='median training Normal channel residual SD after fitting 60 Hz sin/cos + intercept to first 100 samples',
                   scale_V_V_V_Hz=ctx['noise_scale'].tolist(),performance_denominator=750,
                   explanation_subset='all clean-eligible main-pair events, only unchanged-prediction realizations',
                   targets_and_reference='fixed to clean P,Q and clean reference',
                   lime='same 3 mask seeds for clean/noisy explanations, seed variability separately measured'),
        reference_sensitivity='first 12 events in each available pair/direction/correct-confused stratum, next two matched training references',
        simulator=dict(seeds=list(range(24)),classes=[3,5],onset_shifts=[-50,0,50],strengths=[.5,1.,1.5],
            factor_control='original generator background/noise held fixed; shift/scale only fault-induced additive component',
            note='Transient onset shift is an explicit extension of original ramp, not use of fs_idx'),
        checkpoint_sha256=sha(ctx['checkpoint']),generator_sha256=sha(ROOT/'rebuild_experiments.py'),
        methods_sha256=sha(ROOT/'xai_methods.py'),runner_sha256=sha(ROOT/'xai_study.py'),
        physics_sha256=hashlib.sha256(json.dumps(expectations,sort_keys=True).encode()).hexdigest(),
        prior_evidence='earlier IG H1 pilot viewed; comparative/noise study is exploratory, not preregistered confirmatory',
        uncertainty='event-level paired differences, paired method comparisons, noise seeds averaged per event before bootstrap')
    if (OUT/'protocol.json').exists():
        saved=read(OUT/'protocol.json')
        for key in ['sample_ids','checkpoint_sha256','generator_sha256','methods_sha256','runner_sha256','physics_sha256']:
            if saved[key]!=protocol[key]:raise RuntimeError('Protocol mismatch: '+key)
        return
    save(OUT/'physics_expectations.json',expectations)
    save(OUT/'protocol.json',protocol)
    # Full test validation with the exact upstream preprocessing forward.
    test_logits=predict(ctx['model'],ctx['raw'][ctx['test']])
    with np.load(ROOT/'outputs_revision/paper_artifacts/per_seed_predictions.npz') as data:
        assert np.array_equal(ctx['labels'][ctx['test']],data['y_true_42'])
        difference=np.flatnonzero(test_logits.argmax(1)!=data['cnn_42'])
    sample=ctx['raw'][ctx['test'][:32]]
    upstream_norm=ctx['up']['_normalize_raw'](sample)
    from xai_methods import ExactNormalization
    ours=ExactNormalization.apply(torch.from_numpy(sample)).numpy()
    assert np.array_equal(upstream_norm,ours)
    save(OUT/'validation.json',dict(normalization_exact=True,test_size=7500,
        accuracy=float(np.mean(test_logits.argmax(1)==ctx['labels'][ctx['test']])),
        released_disagreements=difference.tolist(),sample_accuracy=float(np.mean(ctx['pred']==ctx['labels'][ctx['sample']])),
        eligible_main=sum(e['pair']=='main' for e in ctx['events']),eligible_control=sum(e['pair']=='control' for e in ctx['events']),
        source='fresh inference with released revision checkpoint; prior Torch-only normalization replaced by exact upstream NumPy forward'))
    print('PREPARED',read(OUT/'validation.json'),flush=True)


def physics_metadata(ctx):
    target=OUT/'physics_metadata.npz'
    if target.exists():return
    generator=instrumented_generator()
    lookup={hashlib.sha256(ctx['raw'][i].tobytes()).hexdigest():int(i) for i in ctx['sample']}
    captured={};np.random.seed(0)
    for original_index in range(50000):
        cls=0 if original_index<10000 else 1+(original_index-10000)//8000
        sig,meta=generator(cls)
        signal=np.stack([sig[k] for k in ['Va','Vb','Vc','freq']],axis=1).astype(np.float32)
        event=lookup.get(hashlib.sha256(signal.tobytes()).hexdigest())
        if event is not None:
            background=meta['background'].astype(np.float32)
            effect=signal-background
            mask=(abs(effect)>1e-5).reshape(10,50,4).any(1).T.reshape(40)
            energy=((effect/ctx['normal_scale'])**2).reshape(10,50,4).sum(1).T.reshape(40)
            captured[event]=(background,mask,energy,meta['fs_idx'],meta.get('dur',0))
    if set(captured)!=set(ctx['sample'].tolist()):raise RuntimeError('Instrumented generator does not reproduce all selected events')
    ids=sorted(captured)
    np.savez(target,event_ids=ids,background=np.stack([captured[i][0] for i in ids]),
        support=np.stack([captured[i][1] for i in ids]),energy=np.stack([captured[i][2] for i in ids]),
        fs_idx=[captured[i][3] for i in ids],duration=[captured[i][4] for i in ids])
    print('PHYSICS METADATA: all 750 waveforms match generator exactly',flush=True)


def clean(ctx):
    directory=OUT/'clean';directory.mkdir(exist_ok=True)
    for index,event in enumerate(ctx['events'],1):
        path=directory/f"{event['event_id']}.json"
        if path.exists():continue
        x=ctx['raw'][event['event_id']];reference=ctx['raw'][event['references'][0]]
        seed=SEED+event['event_id']*10
        maps,diag=explain(ctx['model'],x,reference,event['p'],event['q'],seed,lime_repeats=3)
        # All methods receive the same random intervention sets at every budget.
        interventions=faithfulness(ctx['model'],x,reference,maps,event['p'],event['q'],seed+500000)
        agreement={a+'_'+b:compare_maps(maps[a],maps[b]) for a,b in itertools.combinations(METHODS,2)}
        save(path,dict(**event,maps={k:v.tolist() for k,v in maps.items()},diagnostics=diag,
             faithfulness=interventions,agreement=agreement))
        if index%10==0 or index==1:print(f'CLEAN {index}/{len(ctx["events"])}',flush=True)


def noise(ctx):
    directory=OUT/'noise';directory.mkdir(exist_ok=True)
    protocol=read(OUT/'protocol.json')
    # Model performance uses all 750 including flipped and outside-pair events.
    for level,factor in protocol['noise']['levels'].items():
        for repeat in range(3):
            perf=directory/f'performance_{level}_{repeat}.json'
            noisy=[]
            for event in ctx['sample']:
                rng=np.random.default_rng(np.random.SeedSequence([SEED,int(event),repeat,917]))
                noisy.append(ctx['raw'][event]+rng.normal(size=(500,4)).astype(np.float32)*ctx['noise_scale']*factor)
            noisy=np.stack(noisy).astype(np.float32)
            logits=predict(ctx['model'],noisy);prediction=logits.argmax(1)
            if not perf.exists():
                gap_changes=[]
                for i,p in enumerate(ctx['pred']):
                    q={0:4,4:0,3:5,5:3,1:2,2:1}[int(p)]
                    gap_changes.append(float((logits[i,p]-logits[i,q])-(ctx['logits'][i,p]-ctx['logits'][i,q])))
                save(perf,dict(level=level,repeat=repeat,sigma=(ctx['noise_scale']*factor).tolist(),
                    events=[dict(event_id=int(v),truth=int(ctx['labels'][v]),clean_prediction=int(ctx['pred'][i]),
                                 prediction=int(prediction[i]),gap_change=gap_changes[i]) for i,v in enumerate(ctx['sample'])]))
            eligible=[e for e in ctx['events'] if e['pair']=='main']
            for index,event in enumerate(eligible,1):
                path=directory/f"{level}_{repeat}_{event['event_id']}.json"
                if path.exists():continue
                i=event['position'];unchanged=int(prediction[i])==event['p']
                if not unchanged:
                    save(path,dict(event_id=event['event_id'],level=level,repeat=repeat,unchanged=False,
                        new_prediction=int(prediction[i]),p=event['p'],q=event['q']))
                    continue
                baseline=read(OUT/'clean'/f"{event['event_id']}.json")
                x=noisy[i];reference=ctx['raw'][event['references'][0]];seed=SEED+event['event_id']*10
                maps,diag=explain(ctx['model'],x,reference,event['p'],event['q'],seed,lime_repeats=3)
                faith=faithfulness(ctx['model'],x,reference,maps,event['p'],event['q'],seed+500000,budgets=(4,))
                stability={m:compare_maps(np.asarray(baseline['maps'][m]),maps[m]) for m in METHODS}
                save(path,dict(event_id=event['event_id'],level=level,repeat=repeat,unchanged=True,
                    p=event['p'],q=event['q'],truth=event['truth'],group=event['group'],
                    maps={m:v.tolist() for m,v in maps.items()},diagnostics=diag,stability=stability,faithfulness=faith))
                if index%20==0 or index==1:print(f'NOISE {level} seed{repeat} {index}/{len(eligible)}',flush=True)


def reference_sensitivity(ctx):
    directory=OUT/'reference';directory.mkdir(exist_ok=True)
    selected=[]
    for pair,p,group in itertools.product(['main','control'],[1,2,3,5],['correct','confused']):
        selected.extend([e for e in ctx['events'] if e['pair']==pair and e['p']==p and e['group']==group][:12])
    for index,event in enumerate(selected,1):
        path=directory/f"{event['event_id']}.json"
        if path.exists():continue
        baseline=read(OUT/'clean'/f"{event['event_id']}.json")
        x=ctx['raw'][event['event_id']];seed=SEED+event['event_id']*10
        alternatives=[]
        for refid in event['references'][1:]:
            reference=ctx['raw'][refid]
            maps,diag=explain(ctx['model'],x,reference,event['p'],event['q'],seed,lime_repeats=3)
            faith=faithfulness(ctx['model'],x,reference,maps,event['p'],event['q'],seed+500000,budgets=(4,))
            alternatives.append(dict(reference_id=refid,maps={m:v.tolist() for m,v in maps.items()},
                diagnostics=diag,faithfulness=faith,agreement={m:compare_maps(np.asarray(baseline['maps'][m]),maps[m]) for m in METHODS}))
        converged,diag=ig(ctx['model'],x,ctx['raw'][event['references'][0]],event['p'],event['q'],1024)
        save(path,dict(**event,alternatives=alternatives,ig_convergence=dict(diagnostics=diag,
            agreement=compare_maps(np.asarray(baseline['maps']['IG']),converged),
            l1_grid_difference=float(np.abs(np.asarray(baseline['maps']['IG'])-converged).sum()))))
        print(f'REFERENCE {index}/{len(selected)}',flush=True)


def simulator(ctx):
    directory=OUT/'simulator';directory.mkdir(exist_ok=True)
    generator=instrumented_generator();normal_ids=ctx['train'][ctx['labels'][ctx['train']]==0]
    normal_features=np.sqrt((ctx['raw'][normal_ids,:100]**2).mean(1))/ctx['normal_scale']
    for cls in [3,5]:
        for seed in range(24):
            path=directory/f'{cls}_{seed}.json'
            if path.exists():continue
            np.random.seed(100000+seed);sig,meta=generator(cls)
            raw=np.stack([sig[k] for k in ['Va','Vb','Vc','freq']],axis=1).astype(np.float32)
            background=meta['background'].astype(np.float32);effect=raw-background
            logits=predict(ctx['model'],raw[None])[0];p=int(logits.argmax())
            if p not in (3,5):
                save(path,dict(cls=cls,seed=seed,eligible=False,p=p));continue
            q=5 if p==3 else 3
            feature=np.sqrt((raw[:100]**2).mean(0))/ctx['normal_scale']
            match=int(np.argmin(((normal_features-feature)**2).sum(1)))
            reference=ctx['raw'][normal_ids[match]]
            variants=[]
            for shift,strength in [(s,1.) for s in [-50,0,50]]+[(0,s) for s in [.5,1.5]]:
                changed_effect=np.zeros_like(effect)
                if shift<0:changed_effect[:shift]=effect[-shift:]
                elif shift>0:changed_effect[shift:]=effect[:-shift]
                else:changed_effect=effect.copy()
                changed_effect*=strength;x=background+changed_effect
                new_logits=predict(ctx['model'],x[None])[0]
                maps,diag=explain(ctx['model'],x,reference,p,q,SEED+seed*10,lime_repeats=3)
                mask=(abs(changed_effect)>1e-5).reshape(10,50,4).any(1).T
                energy=((changed_effect/ctx['normal_scale'])**2).sum(1)
                effect_centroid=float((np.arange(500)*energy).sum()/max(energy.sum(),1e-12))
                variants.append(dict(shift=shift,strength=strength,prediction=int(new_logits.argmax()),
                    gap=float(new_logits[p]-new_logits[q]),effect_centroid=effect_centroid,
                    support=mask.reshape(40).tolist(),maps={m:v.tolist() for m,v in maps.items()},diagnostics=diag))
            save(path,dict(cls=cls,seed=seed,eligible=True,p=p,q=q,reference_id=int(normal_ids[match]),variants=variants))
            print(f'SIMULATOR class{cls} {seed+1}/24',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['prepare','clean','noise','reference','simulator','all'],default='all')
    args=parser.parse_args();ctx=context();prepare(ctx)
    if args.stage in ('prepare','all'):physics_metadata(ctx)
    if args.stage in ('clean','all'):clean(ctx)
    if args.stage in ('noise','all'):noise(ctx)
    if args.stage in ('reference','all'):reference_sensitivity(ctx)
    if args.stage in ('simulator','all'):simulator(ctx)
    print('STAGE COMPLETE',args.stage,flush=True)


if __name__=='__main__':main()

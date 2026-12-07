"""Parallel orchestration of fixed noise tasks, with unchanged study settings.

Independent workers compute fixed levels on disjoint event partitions. Existing
results are always skipped. Per-event seeds and outputs match xai_study.noise
exactly. Worker-specific staging files allow safe overlap with the original
resumable process; completed records remain unique by event/level/noise seed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from xai_study import OUT, SEED, context, prepare, read, save
from xai_methods import METHODS, compare_maps, explain, faithfulness, predict


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--level',required=True,choices=['low','medium','high'])
    parser.add_argument('--partition',required=True,type=int,choices=[0,1])
    args=parser.parse_args();ctx=context();prepare(ctx)
    def worker_save(path,value):
        # Never compete with another process's .json.tmp path. If the original
        # process finishes first, keep its same-seed result instead of replacing.
        if path.exists():return
        staging=path.with_name(path.name+f'.worker-{args.level}-{args.partition}')
        save(staging,value)
        if path.exists():staging.unlink(missing_ok=True)
        else:os.replace(staging,path)
    protocol=read(OUT/'protocol.json');factor=protocol['noise']['levels'][args.level]
    directory=OUT/'noise';directory.mkdir(exist_ok=True)
    eligible=[e for e in ctx['events'] if e['pair']=='main'][args.partition::2]
    save(OUT/f'worker_{args.level}_{args.partition}.json',dict(level=args.level,partition=args.partition,partitions=2,
        event_ids=[e['event_id'] for e in eligible],source_sha256=hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest(),
        same_protocol=True,note='Orchestration only; no parameter, sample, target or seed changes.'))
    for repeat in range(3):
        noisy=[]
        for event in ctx['sample']:
            rng=np.random.default_rng(np.random.SeedSequence([SEED,int(event),repeat,917]))
            noisy.append(ctx['raw'][event]+rng.normal(size=(500,4)).astype(np.float32)*ctx['noise_scale']*factor)
        noisy=np.stack(noisy).astype(np.float32);logits=predict(ctx['model'],noisy);prediction=logits.argmax(1)
        perf=directory/f'performance_{args.level}_{repeat}.json'
        if args.partition==0 and not perf.exists():
            gap_changes=[]
            for i,p in enumerate(ctx['pred']):
                q={0:4,4:0,3:5,5:3,1:2,2:1}[int(p)]
                gap_changes.append(float((logits[i,p]-logits[i,q])-(ctx['logits'][i,p]-ctx['logits'][i,q])))
            worker_save(perf,dict(level=args.level,repeat=repeat,sigma=(ctx['noise_scale']*factor).tolist(),events=[
                dict(event_id=int(v),truth=int(ctx['labels'][v]),clean_prediction=int(ctx['pred'][i]),
                     prediction=int(prediction[i]),gap_change=gap_changes[i]) for i,v in enumerate(ctx['sample'])]))
        for index,event in enumerate(eligible,1):
            path=directory/f"{args.level}_{repeat}_{event['event_id']}.json"
            if path.exists():continue
            i=event['position'];unchanged=int(prediction[i])==event['p']
            if not unchanged:
                worker_save(path,dict(event_id=event['event_id'],level=args.level,repeat=repeat,unchanged=False,
                    new_prediction=int(prediction[i]),p=event['p'],q=event['q']));continue
            baseline=read(OUT/'clean'/f"{event['event_id']}.json")
            x=noisy[i];reference=ctx['raw'][event['references'][0]];seed=SEED+event['event_id']*10
            maps,diag=explain(ctx['model'],x,reference,event['p'],event['q'],seed,lime_repeats=3)
            faith=faithfulness(ctx['model'],x,reference,maps,event['p'],event['q'],seed+500000,budgets=(4,))
            stability={m:compare_maps(np.asarray(baseline['maps'][m]),maps[m]) for m in METHODS}
            worker_save(path,dict(event_id=event['event_id'],level=args.level,repeat=repeat,unchanged=True,
                p=event['p'],q=event['q'],truth=event['truth'],group=event['group'],
                maps={m:v.tolist() for m,v in maps.items()},diagnostics=diag,stability=stability,faithfulness=faith))
            if index%20==0 or index==1:print(f'WORKER {args.level} part{args.partition} seed{repeat} {index}/{len(eligible)}',flush=True)
    print('WORKER COMPLETE',args.level,args.partition,flush=True)


if __name__=='__main__':main()

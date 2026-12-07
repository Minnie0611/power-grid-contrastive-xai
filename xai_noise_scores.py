"""Fixed main-pair score changes for all 750 events, including prediction flips.

The original performance files also keep a class-specific foil score for other
classes. This separate artifact makes the reported F consistently z3-z5 for
every event, avoiding an irrelevant mixed-foil average over all six classes.
"""
import numpy as np

from xai_study import OUT,SEED,context,read,save
from xai_methods import predict


def main():
    if (OUT/'noise_fixed_gap.json').exists():return
    save(OUT/'noise_fixed_gap_protocol.json',dict(target='z_Transient-z_UnderFreq for all 750 events',
        abs_changes_orientation_invariant=True,noise_seeds_levels_samples_unchanged=True,
        explanation_targets='clean predicted P vs foil Q unchanged; this artifact only clarifies full-cohort performance score reporting'))
    ctx=context();protocol=read(OUT/'protocol.json');records=[]
    base=ctx['logits'][:,3]-ctx['logits'][:,5]
    for level,factor in protocol['noise']['levels'].items():
        for repeat in range(3):
            noisy=[]
            for event in ctx['sample']:
                rng=np.random.default_rng(np.random.SeedSequence([SEED,int(event),repeat,917]))
                noisy.append(ctx['raw'][event]+rng.normal(size=(500,4)).astype(np.float32)*ctx['noise_scale']*factor)
            logits=predict(ctx['model'],np.stack(noisy).astype(np.float32))
            records.append(dict(level=level,repeat=repeat,events=[
                dict(event_id=int(event),prediction=int(logits[i].argmax()),
                     main_gap_change=float(logits[i,3]-logits[i,5]-base[i])) for i,event in enumerate(ctx['sample'])]))
    save(OUT/'noise_fixed_gap.json',dict(target='z3-z5',records=records))
    print('FIXED MAIN-PAIR NOISE SCORES COMPLETE',flush=True)


if __name__=='__main__':main()

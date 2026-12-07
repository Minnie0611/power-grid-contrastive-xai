"""Post-hoc controlled check of voltage evidence in the main class contrast.

Motivated by voltage attribution in Under-Freq examples; not preregistered.
Use identical generator background/noise across class branches. Hybrid inputs
are diagnostic combinations, never assigned a ground-truth class or accuracy.
"""
import numpy as np

from xai_methods import instrumented_generator,predict
from xai_study import OUT,context,read,save


def main():
    target=OUT/'physics_voltage_probe.json'
    if target.exists():
        print('PROBE ALREADY COMPLETE',flush=True);return
    save(OUT/'physics_voltage_probe_protocol.json',dict(post_hoc=True,
        motivation='Voltage attributions observed in Under-Freq explanations; distinguish absent-foil evidence from unsupported causal claim',
        fixed_seeds=list(range(24)),same_noise_and_background=True,
        target='z_UnderFreq - z_Transient, fixed in every variant',
        variants=['background','underfreq_only','transient_voltage_only','transient_frequency_only',
                  'full_transient','underfreq_plus_transient_voltage'],
        caveat='Hybrid diagnostics are not new labeled benchmarks or physical power-system simulations; do not score accuracy.'))
    ctx=context();generator=instrumented_generator();records=[]
    for seed in range(24):
        np.random.seed(100000+seed);under,umeta=generator(5)
        np.random.seed(100000+seed);trans,tmeta=generator(3)
        np.testing.assert_array_equal(umeta['background'],tmeta['background'])
        background=umeta['background'].astype(np.float32)
        under_raw=np.stack([under[k] for k in ['Va','Vb','Vc','freq']],1).astype(np.float32)
        trans_raw=np.stack([trans[k] for k in ['Va','Vb','Vc','freq']],1).astype(np.float32)
        voltage=(trans_raw-background).copy();voltage[:,3]=0
        frequency=(trans_raw-background).copy();frequency[:,:3]=0
        variants=dict(background=background,underfreq_only=under_raw,
            transient_voltage_only=background+voltage,transient_frequency_only=background+frequency,
            full_transient=trans_raw,underfreq_plus_transient_voltage=under_raw+voltage)
        logits=predict(ctx['model'],np.stack(list(variants.values())))
        scores={name:float(v[5]-v[3]) for name,v in zip(variants,logits)}
        records.append(dict(seed=seed,gaps=scores,
            underfreq_addition_effect=scores['underfreq_only']-scores['background'],
            voltage_added_with_underfreq_fixed=scores['underfreq_plus_transient_voltage']-scores['underfreq_only'],
            transient_voltage_effect=scores['transient_voltage_only']-scores['background'],
            transient_frequency_effect=scores['transient_frequency_only']-scores['background']))
    save(target,dict(post_hoc=True,records=records))
    print('PHYSICS PROBE COMPLETE',flush=True)


if __name__=='__main__':main()

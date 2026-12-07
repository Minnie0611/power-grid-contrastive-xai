"""Completion audit plus independent recomputation of saved actual-data cases."""
import hashlib

import numpy as np

from xai_study import OUT,SEED,context,prepare,read,save
from xai_report import audit_completeness,load_records,budget
from xai_methods import METHODS,explain,predict


def compare_saved(model,x,reference,event,saved):
    maps,_=explain(model,x,reference,event['p'],event['q'],SEED+event['event_id']*10,lime_repeats=3)
    errors={}
    for method in METHODS:
        expected=np.asarray(saved['maps'][method]);actual=maps[method]
        np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1e-4)
        errors[method]=float(abs(actual-expected).max())
    return errors


def main():
    coverage=audit_completeness();ctx=context();prepare(ctx)
    protocol=read(OUT/'protocol.json')
    assert len(set(protocol['sample_ids']))==750
    assert set(protocol['sample_ids'])<=set(ctx['test'].tolist())
    np.testing.assert_array_equal(np.bincount(ctx['labels'][ctx['sample']],minlength=6),[150,120,120,120,120,120])
    training=set(ctx['train'].tolist());clean=load_records('clean')
    for r in clean:
        assert all(ref in training and ctx['labels'][ref]==0 for ref in r['references'])
        assert r['p']==int(ctx['pred'][r['position']])
        assert r['truth']==int(ctx['labels'][r['event_id']])
        for k in (1,2,4,8):
            values=[budget(r,m,k)['random_mean'] for m in METHODS if budget(r,m,k)['available']]
            if values:assert max(values)-min(values)<1e-12
    with np.load(OUT/'physics_metadata.npz') as metadata:
        lookup={int(e):i for i,e in enumerate(metadata['event_ids'])}
        for r in clean:
            support=metadata['support'][lookup[r['event_id']]].reshape(4,10)
            if r['truth']==5:assert not support[:3].any()
            if r['truth']==3:assert not support[:,:2].any()
    checks=[]
    # Actual data include a correct and confused main case and both control labels.
    chosen=[]
    for pair,group,p in [('main','correct',3),('main','confused',5),('control','correct',1),('control','correct',2)]:
        chosen.append(next(r for r in clean if r['pair']==pair and r['group']==group and r['p']==p))
    for r in chosen:
        errors=compare_saved(ctx['model'],ctx['raw'][r['event_id']],ctx['raw'][r['references'][0]],r,r)
        checks.append(dict(kind='clean',event_id=r['event_id'],max_abs_error=errors))
    for level,factor in protocol['noise']['levels'].items():
        event=next(e for e in ctx['events'] if e['pair']=='main' and read(OUT/'noise'/f"{level}_0_{e['event_id']}.json")['unchanged'])
        rng=np.random.default_rng(np.random.SeedSequence([SEED,event['event_id'],0,917]))
        x=ctx['raw'][event['event_id']]+rng.normal(size=(500,4)).astype(np.float32)*ctx['noise_scale']*factor
        saved=read(OUT/'noise'/f"{level}_0_{event['event_id']}.json")
        assert int(predict(ctx['model'],x[None])[0].argmax())==event['p']
        errors=compare_saved(ctx['model'],x,ctx['raw'][event['references'][0]],event,saved)
        checks.append(dict(kind='noise',level=level,event_id=event['event_id'],max_abs_error=errors))
    # Check reported main aggregate against saved event-level effects directly.
    summary=read(OUT/'summary.json')
    for row in summary['clean']['faithfulness']:
        if row['pair']=='main' and row['group']=='all' and row['k']==4:
            selected=[budget(r,row['method'],4) for r in clean if r['pair']=='main' and budget(r,row['method'],4)['available']]
            np.testing.assert_allclose(row['top_minus_random']['mean'],np.mean([b['top_minus_random'] for b in selected]),atol=1e-12)
    result=dict(passed=True,coverage=coverage,training_only_references=True,heldout_unique_sample=True,
        shared_random_controls=True,physics_metadata_channel_checks=True,
        actual_data_recomputation=checks,
        report_sha256=hashlib.sha256((OUT/'report.html').read_bytes()).hexdigest(),
        summary_sha256=hashlib.sha256((OUT/'summary.json').read_bytes()).hexdigest())
    save(OUT/'verification.json',result)
    print('VERIFIED: all required stages, sample/reference invariants, random controls, and 7 actual-data recomputations',flush=True)


if __name__=='__main__':main()

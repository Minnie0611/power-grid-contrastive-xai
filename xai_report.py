"""Aggregate event-level evidence; export JSON, plots and a self-contained HTML report."""
import csv
import html
import itertools
import json
import hashlib
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from xai_study import OUT, ROOT, NAMES, SEED, read, save
from xai_methods import METHODS, compare_maps


def interval(values,seed=SEED):
    values=np.asarray([v for v in values if v is not None and np.isfinite(v)],dtype=float)
    if not len(values):return dict(n=0,mean=None,ci95=None)
    rng=np.random.default_rng(seed)
    averages=[]
    for _ in range(50):
        averages.extend(values[rng.integers(len(values),size=(100,len(values)))].mean(1).tolist())
    return dict(n=len(values),mean=float(values.mean()),ci95=np.quantile(averages,[.025,.975]).tolist())


def load_records(directory):
    return [read(p) for p in sorted((OUT/directory).glob('*.json'))]


def flatten_csv(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        writer.writerows([{k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in r.items()} for r in rows])


def eligible_group(rows,pair,group):
    rows=[r for r in rows if r['pair']==pair]
    if group=='all':return rows
    if group in ('correct','confused'):return [r for r in rows if r['group']==group]
    return [r for r in rows if r['p']==int(group[1:])]


def budget(row,method,k):
    return next(v for v in row['faithfulness'][method] if v['k']==k)


def aggregate_clean(clean):
    rows=[];paired=[];quality=[];agreements=[]
    for pair in ('main','control'):
        for group in ('all','correct','confused','p1','p2','p3','p5'):
            subset=eligible_group(clean,pair,group)
            if not subset:continue
            for k in (1,2,4,8):
                for method in METHODS:
                    selected=[budget(r,method,k) for r in subset if budget(r,method,k)['available']]
                    deltas=[b['top_minus_random'] for b in selected]
                    rows.append(dict(pair=pair,group=group,method=method,k=k,total_events=len(subset),
                        eligible=len(selected),missing=len(subset)-len(selected),
                        top_delta=interval([b['top_delta'] for b in selected]),
                        random_delta=interval([b['random_mean'] for b in selected]),
                        near_zero_delta=interval([b['near_zero_delta'] for b in selected]),
                        top_minus_random=interval(deltas),top_minus_near=interval([b['top_minus_near'] for b in selected]),
                        win_rate=float(np.mean(np.asarray(deltas)>0)) if deltas else None,
                        win_count=int(np.sum(np.asarray(deltas)>0)),
                        max_boundary_jump=interval([b['intervention']['max_boundary_jump'] for b in selected]),
                        boundary_jump_increase=interval([b['intervention']['max_boundary_jump_increase'] for b in selected])))
                for a,b in itertools.combinations(METHODS,2):
                    common=[r for r in subset if budget(r,a,k)['available'] and budget(r,b,k)['available']]
                    paired.append(dict(pair=pair,group=group,k=k,a=a,b=b,
                        difference=interval([budget(r,a,k)['top_minus_random']-budget(r,b,k)['top_minus_random'] for r in common])))
            for a,b in itertools.combinations(METHODS,2):
                key=a+'_'+b
                agreements.append(dict(pair=pair,group=group,a=a,b=b,
                    top_jaccard=interval([r['agreement'][key]['top_jaccard'] for r in subset]),
                    rank_spearman=interval([r['agreement'][key]['rank_spearman'] for r in subset])))
            fits=[f for r in subset for f in r['diagnostics']['LIME']['fits']]
            variability=[]
            for r in subset:
                maps=r['diagnostics']['LIME']['repeat_maps']
                variability.append(float(np.mean([compare_maps(np.asarray(a),np.asarray(b))['top_jaccard'] for a,b in itertools.combinations(maps,2)])))
            quality.append(dict(pair=pair,group=group,events=len(subset),
                lime_fit_r2=interval([r['diagnostics']['LIME']['weighted_holdout_r2'] for r in subset]),
                lime_poor_fit_fraction=float(np.mean([f['fit_flag'] for f in fits])),
                lime_abs_local_prediction_error=interval([np.mean([abs(f['local_prediction_error']) for f in r['diagnostics']['LIME']['fits']]) for r in subset]),
                lime_seed_top_jaccard=interval(variability),
                ig_flagged=int(sum(r['diagnostics']['IG']['convergence_flag'] for r in subset)),
                ig_abs_completeness_residual=interval([abs(r['diagnostics']['IG']['completeness_residual']) for r in subset]),
                seconds={m:interval([r['diagnostics'][m]['seconds'] for r in subset]) for m in METHODS}))
    return dict(faithfulness=rows,method_comparisons=paired,quality=quality,agreement=agreements)


def aggregate_noise(clean):
    baseline={r['event_id']:r for r in clean}
    directory=OUT/'noise'
    performance=[];stability=[];comparisons=[]
    fixed_scores=read(OUT/'noise_fixed_gap.json')['records']
    fixed_lookup={(r['level'],r['repeat'],e['event_id']):e['main_gap_change'] for r in fixed_scores for e in r['events']}
    for level in ('low','medium','high'):
        perfs=[read(directory/f'performance_{level}_{repeat}.json') for repeat in range(3)]
        events=defaultdict(list)
        for perf in perfs:
            for e in perf['events']:
                e['main_gap_change']=fixed_lookup[(level,perf['repeat'],e['event_id'])]
                events[e['event_id']].append(e)
        for scope in ('all','true_main'):
            selected=[v for v in events.values() if scope=='all' or v[0]['truth'] in (3,5)]
            performance.append(dict(level=level,scope=scope,n_events=len(selected),n_realizations=len(selected)*3,
                accuracy=interval([np.mean([e['prediction']==e['truth'] for e in values]) for values in selected]),
                prediction_flip=interval([np.mean([e['prediction']!=e['clean_prediction'] for e in values]) for values in selected]),
                abs_gap_change=interval([np.mean([abs(e['main_gap_change']) for e in values]) for values in selected])))
        realizations=[read(p) for p in directory.glob(f'{level}_*.json') if not p.name.startswith('performance')]
        for group in ('all','correct','confused','p3','p5'):
            candidates=eligible_group(clean,'main',group)
            ids={r['event_id'] for r in candidates}
            unchanged=[r for r in realizations if r['event_id'] in ids and r['unchanged']]
            for method in METHODS:
                byevent=defaultdict(list)
                for r in unchanged:byevent[r['event_id']].append(r)
                def averages(function):
                    values=[]
                    for items in byevent.values():
                        vals=[function(r) for r in items];vals=[v for v in vals if v is not None]
                        if vals:values.append(float(np.mean(vals)))
                    return values
                def faith_value(r,key):
                    b=budget(r,method,4)
                    return b[key] if b['available'] else None
                def faith_change(r):
                    b=budget(r,method,4);old=budget(baseline[r['event_id']],method,4)
                    if b['available'] and old['available']:return b['top_minus_random']-old['top_minus_random']
                    return None
                stability.append(dict(level=level,group=group,method=method,
                    clean_candidate_events=len(candidates),total_realizations=len(candidates)*3,
                    unchanged_realizations=len(unchanged),flipped_realizations=len(candidates)*3-len(unchanged),
                    events_with_unchanged=len(byevent),
                    top_jaccard=interval(averages(lambda r:r['stability'][method]['top_jaccard'])),
                    rank_spearman=interval(averages(lambda r:r['stability'][method]['rank_spearman'])),
                    top_changed_fraction=interval(averages(lambda r:float(r['stability'][method]['top_jaccard']<1) if r['stability'][method]['top_jaccard'] is not None else None)),
                    noisy_top_minus_random=interval(averages(lambda r:faith_value(r,'top_minus_random'))),
                    faithfulness_change=interval(averages(faith_change)),
                    lime_holdout_r2=interval(averages(lambda r:r['diagnostics']['LIME']['weighted_holdout_r2'])) if method=='LIME' else None,
                    ig_flag_rate=interval(averages(lambda r:float(r['diagnostics']['IG']['convergence_flag']))) if method=='IG' else None))
            for a,b in itertools.combinations(METHODS,2):
                paired_values={key:defaultdict(list) for key in ['top_jaccard','rank_spearman','top_minus_random']}
                for r in unchanged:
                    for key in ['top_jaccard','rank_spearman']:
                        av,bv=r['stability'][a][key],r['stability'][b][key]
                        if av is not None and bv is not None:
                            paired_values[key][r['event_id']].append(av-bv)
                    av,bv=budget(r,a,4),budget(r,b,4)
                    if av['available'] and bv['available']:
                        paired_values['top_minus_random'][r['event_id']].append(av['top_minus_random']-bv['top_minus_random'])
                comparisons.append(dict(level=level,group=group,a=a,b=b,
                    **{key:interval([float(np.mean(values)) for values in byevent.values()]) for key,byevent in paired_values.items()}))
    return dict(performance=performance,stability=stability,method_comparisons=comparisons)


def physics_record(scores,support,energy):
    scores=np.asarray(scores);support=np.asarray(support,bool);energy=np.asarray(energy)
    absolute=abs(scores);positive=np.maximum(scores,0)
    total=max(absolute.sum(),1e-12);positive_total=max(positive.sum(),1e-12)
    fraction=float(support.mean())
    mass=float(absolute[support].sum()/total)
    return dict(support_fraction=fraction,absolute_support_mass=mass,
        positive_support_mass=float(positive[support].sum()/positive_total),
        support_density_ratio=mass/fraction if fraction>0 else None,
        channel_absolute_share=(absolute.reshape(4,10).sum(1)/total).tolist(),
        channel_positive_share=(positive.reshape(4,10).sum(1)/positive_total).tolist(),
        pre100_absolute_share=float(absolute.reshape(4,10)[:,:2].sum()/total),
        effect_energy_spearman=float(spearmanr(absolute,energy).statistic) if np.std(energy)>0 and np.std(absolute)>0 else None)


def aggregate_physics(clean):
    metadata=np.load(OUT/'physics_metadata.npz');lookup={int(e):i for i,e in enumerate(metadata['event_ids'])}
    rows=[]
    for r in clean:
        i=lookup[r['event_id']]
        for method in METHODS:
            record=physics_record(r['maps'][method],metadata['support'][i],metadata['energy'][i])
            rows.append(dict(event_id=r['event_id'],pair=r['pair'],truth=r['truth'],p=r['p'],group=r['group'],method=method,**record))
    summaries=[]
    for truth,group,method in itertools.product([1,2,3,5],['all','correct','confused'],METHODS):
        selected=[r for r in rows if r['truth']==truth and r['method']==method and (group=='all' or r['group']==group)]
        if not selected:continue
        summaries.append(dict(truth=truth,class_name=NAMES[truth],group=group,method=method,n=len(selected),
            absolute_support_mass=interval([r['absolute_support_mass'] for r in selected]),
            positive_support_mass=interval([r['positive_support_mass'] for r in selected]),
            support_fraction=interval([r['support_fraction'] for r in selected]),
            density_ratio=interval([r['support_density_ratio'] for r in selected]),
            pre100_absolute_share=interval([r['pre100_absolute_share'] for r in selected]),
            channel_absolute_share=[interval([r['channel_absolute_share'][c] for r in selected]) for c in range(4)],
            channel_positive_share=[interval([r['channel_positive_share'][c] for r in selected]) for c in range(4)]))
    probe=read(OUT/'physics_voltage_probe.json')['records']
    probe_summary={key:interval([r[key] for r in probe]) for key in
        ['underfreq_addition_effect','voltage_added_with_underfreq_fixed','transient_voltage_effect','transient_frequency_effect']}
    probe_summary['voltage_addition_lowers_underfreq_gap_fraction']=float(np.mean([r['voltage_added_with_underfreq_fixed']<0 for r in probe]))
    return dict(events=rows,summary=summaries,posthoc_voltage_probe=probe_summary)


def centroid(scores):
    mass=abs(np.asarray(scores).reshape(4,10)).sum(0)
    return float(np.dot(mass,np.arange(25,500,50))/max(mass.sum(),1e-12))


def aggregate_additional(clean):
    references=load_records('reference');reference_rows=[];convergence=[]
    for r in references:
        convergence.append(dict(event_id=r['event_id'],pair=r['pair'],**r['ig_convergence']))
        for alt in r['alternatives']:
            for method in METHODS:
                faith=budget(alt,method,4)
                reference_rows.append(dict(event_id=r['event_id'],pair=r['pair'],method=method,
                    top_jaccard=alt['agreement'][method]['top_jaccard'],
                    rank_spearman=alt['agreement'][method]['rank_spearman'],
                    top_minus_random=faith['top_minus_random'] if faith['available'] else None))
    reference_summary=[]
    for pair,method in itertools.product(['main','control'],METHODS):
        grouped=defaultdict(list)
        for r in reference_rows:
            if r['pair']==pair and r['method']==method:grouped[r['event_id']].append(r)
        reference_summary.append(dict(pair=pair,method=method,n=len(grouped),
            **{key:interval([np.mean([v[key] for v in items if v[key] is not None]) for items in grouped.values() if any(v[key] is not None for v in items)])
               for key in ['top_jaccard','rank_spearman','top_minus_random']}))
    simulator=load_records('simulator');simulation=[]
    for r in simulator:
        if not r['eligible']:continue
        original=next(v for v in r['variants'] if v['shift']==0 and v['strength']==1)
        for method in METHODS:
            origin_centroid=centroid(original['maps'][method])
            for v in r['variants']:
                if v is original:continue
                observed=centroid(v['maps'][method])-origin_centroid
                actual=v['effect_centroid']-original['effect_centroid']
                simulation.append(dict(cls=r['cls'],seed=r['seed'],method=method,shift=v['shift'],strength=v['strength'],
                    prediction_unchanged=v['prediction']==original['prediction'],
                    gap_change=v['gap']-original['gap'],explanation_centroid_shift=observed,effect_centroid_shift=actual,
                    tracks_direction=bool(observed*actual>0) if v['shift'] else None,
                    centroid_shift_error=abs(observed-actual) if v['shift'] else None,
                    map_comparison=compare_maps(np.asarray(original['maps'][method]),np.asarray(v['maps'][method]))))
    simulation_summary=[]
    for cls,method,variant in itertools.product([3,5],METHODS,['shift','strength']):
        rows=[r for r in simulation if r['cls']==cls and r['method']==method and ((r['shift']!=0) if variant=='shift' else (r['strength']!=1))]
        grouped=defaultdict(list)
        for r in rows:grouped[r['seed']].append(r)
        if not rows:continue
        simulation_summary.append(dict(cls=cls,method=method,variant=variant,n_families=len(grouped),
            prediction_unchanged=interval([np.mean([v['prediction_unchanged'] for v in items]) for items in grouped.values()]),
            direction_tracks=interval([np.mean([v['tracks_direction'] for v in items]) for items in grouped.values()]) if variant=='shift' else None,
            centroid_error=interval([np.mean([v['centroid_shift_error'] for v in items]) for items in grouped.values()]) if variant=='shift' else None,
            map_jaccard=interval([np.mean([v['map_comparison']['top_jaccard'] for v in items if v['map_comparison']['top_jaccard'] is not None]) for items in grouped.values() if any(v['map_comparison']['top_jaccard'] is not None for v in items)]),
            score_strength_change=interval([next(v['gap_change'] for v in items if v['strength']==1.5)-next(v['gap_change'] for v in items if v['strength']==.5) for items in grouped.values()]) if variant=='strength' else None))
    return dict(reference=reference_summary,ig_convergence=convergence,simulator_events=simulation,
        simulator_summary=simulation_summary,simulator_ineligible=sum(not r['eligible'] for r in simulator))


def audit_completeness():
    protocol=read(OUT/'protocol.json');events=protocol['explanation_events']
    for filename,key in [('rebuild_experiments.py','generator_sha256'),('xai_methods.py','methods_sha256'),('xai_study.py','runner_sha256')]:
        assert hashlib.sha256((ROOT/filename).read_bytes()).hexdigest()==protocol[key]
    clean=load_records('clean')
    assert len(clean)==len(events) and {r['event_id'] for r in clean}=={r['event_id'] for r in events}
    main=[e for e in events if e['pair']=='main']
    noise_paths=[p for p in (OUT/'noise').glob('*.json') if not p.name.startswith('performance')]
    assert len(noise_paths)==len(main)*9
    for level,repeat in itertools.product(['low','medium','high'],range(3)):
        performance=read(OUT/'noise'/f'performance_{level}_{repeat}.json')
        assert len(performance['events'])==750
        for event in main:
            r=read(OUT/'noise'/f"{level}_{repeat}_{event['event_id']}.json")
            assert r['p']==event['p'] and r['q']==event['q']
            if r['unchanged']:assert set(r['maps'])==set(METHODS)
    expected_refs=[]
    for pair,p,group in itertools.product(['main','control'],[1,2,3,5],['correct','confused']):
        expected_refs.extend([e['event_id'] for e in events if e['pair']==pair and e['p']==p and e['group']==group][:12])
    assert {r['event_id'] for r in load_records('reference')}==set(expected_refs)
    assert len(load_records('simulator'))==48
    metadata=np.load(OUT/'physics_metadata.npz')
    assert set(metadata['event_ids'].tolist())==set(protocol['sample_ids'])
    assert np.all(np.isfinite(metadata['energy'])) and np.all(metadata['energy']>=0)
    for r in clean:
        assert set(r['maps'])==set(METHODS)
        assert len(r['diagnostics']['LIME']['fits'])==3
        for method in METHODS:
            assert len(r['maps'][method])==40
            for b in r['faithfulness'][method]:
                if b['available']:
                    assert len(b['top_units'])==b['k']
                    assert all(r['maps'][method][i]>0 for i in b['top_units'])
    assert (OUT/'plausibility.json').exists()
    assert len(read(OUT/'physics_voltage_probe.json')['records'])==24
    fixed=read(OUT/'noise_fixed_gap.json')['records']
    assert len(fixed)==9 and all(len(r['events'])==750 for r in fixed)
    for record in fixed:
        canonical=read(OUT/'noise'/f"performance_{record['level']}_{record['repeat']}.json")
        assert [(e['event_id'],e['prediction']) for e in record['events']]==[(e['event_id'],e['prediction']) for e in canonical['events']]
    return dict(clean_events=len(clean),noise_realizations=len(noise_paths),
        performance_realizations=750*9,reference_events=len(expected_refs),simulator_families=48,
        all_three_methods=True,shared_fixed_targets=True,positive_rankings=True)


def plots(result,clean):
    figures=OUT/'figures';figures.mkdir(exist_ok=True)
    palette={'IG':'#c2410c','LIME':'#2563eb','Occlusion':'#15803d'}
    fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
    for method in METHODS:
        rows=[r for r in result['clean']['faithfulness'] if r['pair']=='main' and r['group']=='all' and r['method']==method]
        mean=np.array([r['top_minus_random']['mean'] for r in rows])
        ci=np.array([r['top_minus_random']['ci95'] for r in rows])
        ax.plot([r['k'] for r in rows],mean,'o-',color=palette[method],label=method)
        ax.fill_between([r['k'] for r in rows],ci[:,0],ci[:,1],color=palette[method],alpha=.12)
    ax.axhline(0,color='black',lw=.7);ax.set(xlabel='Number of replaced channel-window units (of 40)',
        ylabel='Mean gap drop: Top minus Random',title='Faithfulness comparison | main pair | 95% event bootstrap CI',xticks=[1,2,4,8])
    ax.grid(alpha=.15);ax.legend();fig.savefig(figures/'faithfulness.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for method in METHODS:
        rows=[next(r for r in result['noise']['stability'] if r['group']=='all' and r['method']==method and r['level']==level) for level in ['low','medium','high']]
        for ax,key,title in zip(axes,['top_jaccard','rank_spearman'],['Overlap of top positive units','Signed-rank agreement']):
            means=np.array([r[key]['mean'] for r in rows]);ci=np.array([r[key]['ci95'] for r in rows])
            ax.errorbar([0,1,2],means,yerr=np.stack([means-ci[:,0],ci[:,1]-means]),fmt='o-',color=palette[method],label=method,capsize=3)
            ax.set(title=title,xticks=[0,1,2],xticklabels=['Low','Medium','High'],xlabel='Added sensor noise',ylim=(-.05,1.05));ax.grid(alpha=.15)
    axes[0].set_ylabel('Clean vs noisy explanation | unchanged predictions');axes[1].legend()
    fig.savefig(figures/'noise_stability.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    for ax,truth in zip(axes,[3,5]):
        rows=[next(r for r in result['physics']['summary'] if r['truth']==truth and r['group']=='correct' and r['method']==method) for method in METHODS]
        for index,method in enumerate(METHODS):
            ax.bar(np.arange(4)+(index-1)*.24,[r['mean'] for r in rows[index]['channel_absolute_share']],width=.23,label=method,color=palette[method])
        ax.set(title=f'{NAMES[truth]} | correct cases',xticks=range(4),xticklabels=['Va','Vb','Vc','Frequency'],ylabel='Fraction of absolute attribution',ylim=(0,1))
    axes[1].legend();fig.savefig(figures/'channel_contributions.png',dpi=180);plt.close(fig)
    # Fixed first main correct event, never selected by visually attractive outcome.
    event=next(r for r in clean if r['pair']=='main' and r['group']=='correct')
    maps=np.stack([event['maps'][m] for m in METHODS]).reshape(3,4,10)
    fig,axes=plt.subplots(3,1,figsize=(9,6),layout='constrained')
    for ax,method,scores in zip(axes,METHODS,maps):
        limit=max(abs(scores).max(),1e-8)
        im=ax.imshow(scores,cmap='RdBu_r',vmin=-limit,vmax=limit,aspect='auto',extent=(0,500,3.5,-.5))
        ax.set(title=method,yticks=range(4),yticklabels=['Va','Vb','Vc','Freq']);fig.colorbar(im,ax=ax,label='Signed contribution')
    axes[-1].set_xlabel('Time (nominal ms)');fig.suptitle(f"Fixed illustrative event {event['event_id']}: {NAMES[event['p']]} vs {NAMES[event['q']]}")
    fig.savefig(figures/'method_maps.png',dpi=180);plt.close(fig)


def fmt(value,digits=3):
    if value is None:return 'N/A'
    if isinstance(value,dict):
        if value['mean'] is None:return 'N/A'
        return f"{value['mean']:.{digits}f} [{value['ci95'][0]:.{digits}f}, {value['ci95'][1]:.{digits}f}]"
    return f'{value:.{digits}f}'


def table(headers,rows):
    return '<table><thead><tr>'+''.join('<th>'+html.escape(str(h))+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table>'


def report(result):
    faith=[r for r in result['clean']['faithfulness'] if r['pair']=='main' and r['group']=='all' and r['k']==4]
    quality=[r for r in result['clean']['quality'] if r['pair']=='main' and r['group']=='all'][0]
    convergence=result['additional']['ig_convergence']
    plausibility=read(OUT/'plausibility.json')
    low_stability=[r for r in result['noise']['stability'] if r['group']=='all' and r['level']=='low']
    parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>电网故障 Contrastive XAI 实验报告</title>',
        '<style>body{max-width:1100px;margin:40px auto;padding:0 24px;font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif;color:#17212b;background:#fafbfc}h1,h2{line-height:1.3}h2{margin-top:42px}table{border-collapse:collapse;width:100%;font-size:14px;margin:18px 0}td,th{border:1px solid #d6dde4;padding:9px;text-align:left}th{background:#edf2f7}img{max-width:100%;background:white}code{background:#edf2f7;padding:2px 5px}.note{padding:16px;background:#fff3d6;border-left:4px solid #d39b1d}a{color:#1663a6}</style>',
        '<h1>三种解释方法的比较、噪声稳定性与物理一致性</h1>',
        '<p>研究对象：冻结的 seed-42 1D-CNN；合成电网事件；主类别对 Transient ↔ Under-frequency；控制类别对 SLG ↔ 3-phase。</p>',
        '<div class="note">这是对既有 IG 试验的后续探索性研究。不是新的模型训练，也不是对真实电网部署效果的验证。全部数值来自保存的逐事件结果；未按照结果挑选或移除样本。</div>',
        '<h2>先看结果</h2>',
        '<p>忠实度：下表直接列出三种方法在主要预算（替换4单元）的事件级优势；区间低于/跨过零的情形同样保留，不能只展示成功案例。</p>',
        table(['方法','重要片段相对随机片段的额外影响','胜过随机的样本比例'],[[r['method'],fmt(r['top_minus_random']),f"{r['win_rate']*100:.1f}%"] for r in faith]),
        '<p>轻微噪声下，即使预测未改变，解释的重要片段也可能变化。Top集合完全一致时Jaccard为1；下表越接近1越稳定。</p>',
        table(['方法','低噪声Top重叠','低噪声下Top集合发生变化的比例'],[[r['method'],fmt(r['top_jaccard']),fmt(r['top_changed_fraction'])] for r in low_stability]),
        '<p>物理一致性只能分层解读：先核对生成器实际影响了哪些信号，再检查解释落点与受控干预。欠频解释仍使用电压信息；时间移动检查也不是每次都成功。因此不能把总体忠实度较好等同于完全符合物理规律。</p>',
        '<p class="note">最明显的限制是参考敏感性：换用另外两个匹配的训练Normal参考后，主类别对的重要片段重叠均值仅约0.33–0.36。当前解释依赖参考选择，不能把单张热图视为唯一答案。</p>',
        '<h2>1. 数据与统一实验设置</h2>',
        f"<p>沿用之前测试集分层随机抽取的 750/7,500 条。主类别对实际纳入 {len([e for e in result['protocol']['explanation_events'] if e['pair']=='main'])} 条，控制类别对 {len([e for e in result['protocol']['explanation_events'] if e['pair']=='control'])} 条。true 与 predicted 均属于对应类别对才解释；正确/混淆、两个预测方向分别统计。所有 750 条都保留在噪声预测性能统计中。</p>",
        '<p>共同解释 F=z_P−z_Q；4 通道 × 10 个时间段；每段 50 个采样点。参考信号只从训练集 Normal 事件匹配，噪声下保持同一参考。替换后重新执行整条波形的标准化。IG 512 步；LIME 1,024 个拟合掩码+256 个独立检查掩码、3 个种子、加权 Ridge；Occlusion 逐个参考片段替换，窗口/步长 50。每事件/预算共同使用 100 次随机替换。</p>',
        '<p>LIME 使用自定义通道×时间掩码适配，拟合原论文的局部加权线性目标；没有把类别概率或绝对归因混入类别分数差比较。主表是三个 LIME 种子的系数均值；随机种子波动另行报告。</p>',
        '<h2>2. 忠实度：重要片段是否真的影响模型？</h2>',
        '<p>主要预算为 4 个单元，即 40 个单元的 10%。只选择 signed contribution 为正的 Top 单元；不足预算时明确记缺失，不补入负贡献。下表为主类别对合并结果，方括号是以事件为单位 5,000 次 bootstrap 的 95% 区间。</p>',
        table(['方法','可用事件','Top 分数差下降','Random 下降','Near-zero 下降','Top−Random（95%区间）','胜过随机均值'],
              [[r['method'],f"{r['eligible']}/{r['total_events']}",fmt(r['top_delta']['mean']),fmt(r['random_delta']['mean']),fmt(r['near_zero_delta']['mean']),fmt(r['top_minus_random']),f"{100*r['win_rate']:.1f}%"] for r in faith]),
        '<img src="figures/faithfulness.png" alt="Three method faithfulness comparison">',
        '<p>方法之间要比较同一事件上的差值。下表的正值表示 A 的 Top−Random 大于 B；区间跨零时，不宣称存在明确优势。</p>',
        table(['A','B','配对差值 A−B（95%区间）'],[[r['a'],r['b'],fmt(r['difference'])] for r in result['clean']['method_comparisons'] if r['pair']=='main' and r['group']=='all' and r['k']==4]),
        '<p class="note">Occlusion 本身用片段替换定义重要性，因此在同类替换测试中具有直接优势，k=1 尤其接近自我检验。不能仅凭这张表宣布它“总体最好”；需要同时查看噪声稳定性、参考敏感性和独立的生成器干预。</p>',
        '<h3>正确预测与混淆样本</h3>',
        table(['分组','方法','n','Top−Random（95%区间）'],[[r['group'],r['method'],r['eligible'],fmt(r['top_minus_random'])] for r in result['clean']['faithfulness'] if r['pair']=='main' and r['group'] in ('correct','confused','p3','p5') and r['k']==4]),
        '<h3>控制类别对：SLG vs 三相故障</h3>',
        table(['方法','n','Top下降','Random下降','Top−Random（95%区间）'],[[r['method'],r['eligible'],fmt(r['top_delta']['mean']),fmt(r['random_delta']['mean']),fmt(r['top_minus_random'])] for r in result['clean']['faithfulness'] if r['pair']=='control' and r['group']=='all' and r['k']==4]),
        '<h3>解释器数值质量</h3>',
        f"<p>主类别对 LIME 平均加权 held-out R²：{fmt(quality['lime_fit_r2'])}；低于 0.5 的拟合比例 {quality['lime_poor_fit_fraction']*100:.1f}%。三个种子 Top 集合平均 Jaccard：{fmt(quality['lime_seed_top_jaccard'])}。IG 完整性误差触发标记 {quality['ig_flagged']}/{quality['events']}，绝对误差均值 {fmt(quality['ig_abs_completeness_residual'])}。拟合差或数值标记均保留，不按效果删除。</p>",
        table(['方法','每事件解释耗时秒（均值及95%区间）'],[[m,fmt(quality['seconds'][m])] for m in METHODS]),
        '<p>耗时来自本机并行运行，只作记录，不是隔离硬件条件下的公平速度基准。环境版本与CPU设置保存在 environment.json。</p>',
        f"<p>LIME 在未修改样本处的预测绝对误差：{fmt(quality['lime_abs_local_prediction_error'])}。这与 held-out R² 分别反映锚点和扰动邻域的拟合质量。</p>",
        '<h2>3. 噪声下：判断没变，解释会不会变？</h2>',
        '<p>训练 Normal 的前 100 点拟合并去除 60 Hz 正弦/余弦和常数项，取每通道残差标准差的中位数作为尺度；避免把 120 V 的正常载波当作传感器噪声。低/中/高新增高斯噪声分别为该尺度的 0.25/0.5/1.0 倍，3 个种子。同一事件在各强度使用同一标准高斯噪声，便于比较；噪声下不改变 P、Q、参考或 LIME 掩码种子。</p>',
        f"<p>基础通道尺度 [Va,Vb,Vc,f] = {result['protocol']['noise']['scale_V_V_V_Hz']}（V,V,V,Hz）。这里的低/中/高是本实验相对强度，不是经过设备标准认证的噪声等级。</p>",
        table(['噪声','750条准确率','预测翻转率','类别分数差绝对变化'],[[r['level'],fmt(r['accuracy']),fmt(r['prediction_flip']),fmt(r['abs_gap_change'])] for r in result['noise']['performance'] if r['scope']=='all']),
        '<p>上表分数差变化统一使用 z_Transient−z_UnderFreq，对全部750条保持同一量；不会因预测翻转而更换目标。noise_fixed_gap.json 单独保存该全队列指标；原始 performance 文件中的其他类别备选分数仍保留，未混用于本表。</p>',
        '<p>以下解释指标只针对原预测未改变的主类别对实现；翻转样本仍在上表中。先在每事件内平均噪声种子，再对事件 bootstrap，避免将多个种子当成多个独立事件。Top Jaccard 为1表示集合完全相同，Spearman 为1表示排序完全相同。</p>',
        table(['噪声','方法','未翻转实现/总实现','Top重叠 Jaccard','排序 Spearman','Top集合有变化的比例','噪声下Top−Random'],[[r['level'],r['method'],f"{r['unchanged_realizations']}/{r['total_realizations']}",fmt(r['top_jaccard']),fmt(r['rank_spearman']),fmt(r['top_changed_fraction']),fmt(r['noisy_top_minus_random'])] for r in result['noise']['stability'] if r['group']=='all']),
        '<img src="figures/noise_stability.png" alt="Noise stability">',
        '<p>同一事件、同一噪声实现上的方法配对差值如下。正值表示A更稳定；先在事件内平均多个噪声实现，再估计区间。</p>',
        table(['噪声','A','B','Top重叠差 A−B','排序相关差 A−B'],[[r['level'],r['a'],r['b'],fmt(r['top_jaccard']),fmt(r['rank_spearman'])] for r in result['noise']['method_comparisons'] if r['group']=='all']),
        table(['噪声','LIME held-out R²（未翻转子集）','IG误差标记比例（未翻转子集）'],[[level,
            fmt(next(r for r in result['noise']['stability'] if r['level']==level and r['group']=='all' and r['method']=='LIME')['lime_holdout_r2']),
            fmt(next(r for r in result['noise']['stability'] if r['level']==level and r['group']=='all' and r['method']=='IG')['ig_flag_rate'])] for level in ['low','medium','high']]),
        '<h2>4. 与物理预期是否一致？</h2>',
        '<p>分析前已保存 physics_expectations.json：Transient 的生成器在三相电压和频率加入逐渐增强的摆动，实际不使用随机 fs_idx；Under-frequency 只在频率的实际故障窗口加入下降。SLG 影响 Va 和频率，三相故障影响三相与频率。已逐条重新生成并核对抽样的750条波形，提取每条真实故障分量的通道与时间支持，而不是套用其他类别的窗口。</p>',
        '<p>下表“支持区域归因占比”指绝对归因落在生成器实际改动过的通道×时间单元的比例。“密度比”除以支持区域本身占全部40单元的比例；1是均匀分布的参考，不是统计显著性阈值。</p>',
        '<p>支持区域按50点窗口计算：窗口内只要有非零故障分量就计入，因此边界窗口会包含部分尚未受影响的采样点。这是粗尺度覆盖度，不是逐点精确定位分数。</p>',
        table(['真实类别（正确预测）','方法','n','支持区域归因占比','相对均匀密度比','频率通道占比','前100点归因占比'],[[r['class_name'],r['method'],r['n'],fmt(r['absolute_support_mass']),fmt(r['density_ratio']),fmt(r['channel_absolute_share'][3]),fmt(r['pre100_absolute_share'])] for r in result['physics']['summary'] if r['group']=='correct']),
        '<img src="figures/channel_contributions.png" alt="Channel attribution shares">',
        '<p class="note">这属于“与合成生成规则的吻合程度”，不是物理因果正确率。对于 Under-frequency vs Transient，未发生电压摆动可以是排除 Transient 的有效证据；因此落在电压或故障窗口之外的归因不能自动判错。逐事件标准化也会耦合窗口内外。真实欠频不保证只有频率变化；真实暂态稳定性也不能由这个简化加性摆动完全表示。</p>',
        '<p>上游还把 Under-Freq 注释为“load loss”。按<a href="https://techdoc.relays.protection-control.abb/r/REC615-and-RER615-Technical-Manual/2.0/en-US/Application?contentId=dBaWLPYCbMA~0uwh6ouqBg">ABB频率保护手册</a>，负荷超过发电时频率下降，反向失衡时频率上升；因此分析采用“欠频/发电不足或负荷增加”的解释，不把上游这条注释当作物理机理依据。</p>',
        '<h3>事后补充：欠频解释为什么也关注电压？</h3>',
        '<p>看到欠频样本存在电压归因后，额外保存了事后检查计划：24个固定生成器种子，在同一背景与噪声上分别加欠频分量、暂态电压分量和暂态频率分量。固定解释方向为 Under-frequency−Transient；混合输入只作诊断，不赋予真实类别或计算准确率。</p>',
        table(['控制改变','固定 Under−Transient 分数差变化（95%区间）'],[
            ['加入欠频分量，背景不变',fmt(result['physics']['posthoc_voltage_probe']['underfreq_addition_effect'])],
            ['欠频分量保持不变，再加入暂态电压摆动',fmt(result['physics']['posthoc_voltage_probe']['voltage_added_with_underfreq_fixed'])],
            ['仅加入暂态电压摆动',fmt(result['physics']['posthoc_voltage_probe']['transient_voltage_effect'])],
            ['仅加入暂态频率摆动',fmt(result['physics']['posthoc_voltage_probe']['transient_frequency_effect'])]]),
        '<p>这项检查可说明模型的类别对比是否会利用电压摆动的存在/缺失，但不能证明每个电压归因都正确，也不能替代预先规划的物理检查。它是由已观察到的结果启发的事后分析，不能包装成事前假设验证。</p>',
        '<h3>独立生成器检查：移动故障分量、改变强度</h3>',
        '<p>每类24个固定种子的生成器家庭。保持背景、噪声和其他随机因素不变，仅将故障分量移动±50点，或缩放为0.5/1/1.5倍。Transient 的时间移动是对原渐变包络的明确扩展，不是原 fs_idx 参数。保留固定 P/Q，即使预测改变也不从这项检查删除。</p>',
        table(['类别','方法','家庭数','时间移动方向跟随比例','归因质心移动误差（点）'],[[NAMES[r['cls']],r['method'],r['n_families'],fmt(r['direction_tracks']),fmt(r['centroid_error'])] for r in result['additional']['simulator_summary'] if r['variant']=='shift']),
        '<p>质心用绝对归因计算，比较故障能量质心实际移动；+50点可能发生窗口边缘截断，因此不假设恰好移动50。方向跟随不是充分的解释正确性证明。</p>',
        table(['类别','方法','家庭数','强度1.5 vs 0.5的固定P−Q分数变化','重要片段重叠'],[[NAMES[r['cls']],r['method'],r['n_families'],fmt(r['score_strength_change']),fmt(r['map_jaccard'])] for r in result['additional']['simulator_summary'] if r['variant']=='strength']),
        '<p>强度变化对同一个模型分数的影响与解释方法无关，表中重复列出仅便于对照；不预设分数必须单调增加。</p>',
        '<h2>5. 参考信号敏感性、方法分歧与替换伪影</h2>',
        '<p>按类别对×方向×正确/混淆顺序固定取每层前12个事件，另用第二、第三近的训练 Normal 参考。下表先在每事件内平均两个替代参考，再给事件区间。</p>',
        table(['类别对','方法','事件数','更换参考后Top重叠','更换参考后Top−Random'],[[r['pair'],r['method'],r['n'],fmt(r['top_jaccard']),fmt(r['top_minus_random'])] for r in result['additional']['reference']]),
        table(['IG数值检查','事件数','512 vs 1024 Top重叠','排序相关','1024步完整性绝对误差'],[['固定分层子集',len(convergence),fmt(interval([r['agreement']['top_jaccard'] for r in convergence])),fmt(interval([r['agreement']['rank_spearman'] for r in convergence])),fmt(interval([abs(r['diagnostics']['completeness_residual']) for r in convergence]))]]),
        table(['方法A','方法B','主类别对Top重叠','排序相关'],[[r['a'],r['b'],fmt(r['top_jaccard']),fmt(r['rank_spearman'])] for r in result['clean']['agreement'] if r['pair']=='main' and r['group']=='all']),
        '<img src="figures/method_maps.png" alt="Fixed event three signed maps">',
        '<p>以上示例按固定顺序取首个正确主类别对样本，未按视觉效果挑选。每种方法的色条单独标示；颜色强度不能直接跨方法比数值。</p>',
        table(['方法','替换4单元后的最大边界跳变（通道SD单位）','最大边界跳变增加'],[[r['method'],fmt(r['max_boundary_jump']),fmt(r['boundary_jump_increase'])] for r in faith]),
        '<p>另取训练数据八个信号摘要特征的0.5%–99.5%范围作为经验包络：三相RMS、频率最小/最大值/标准差、电压/频率边界跳变。下表是至少一项超出范围的比例；并列原始、Top、近零、随机输入，不据此删除结果。</p>',
        table(['类别对','方法','n','原始越界比例','Top越界比例','Near-zero越界比例','Random平均越界比例'],[[r['pair'],r['method'],r['n'],fmt(r['original_flag']),fmt(r['top_flag']),fmt(r['near_flag']),fmt(r['random_flag_fraction'])] for r in plausibility['summaries']]),
        '<p>边界跳变和有限特征经验包络均不能保证输入处于训练分布或物理可实现；它们是需要保留的伪影诊断，不是有效性通行证。</p>',
        '<h2>6. 可复现性与当前结论边界</h2>',
        f"<p>完整性检查：{html.escape(json.dumps(result['audit'],ensure_ascii=False))}。测试集校验：{html.escape(json.dumps(result['validation'],ensure_ascii=False))}。</p>",
        '<p>冻结 checkpoint、生成器/方法/脚本哈希、抽样ID和设置见 protocol.json。原协议在序列化预检失败时保留为 protocol_initial_preflight.json；修复只是将NumPy布尔量转换为JSON布尔量，在任何逐事件结果保存前记录。没有根据比较结果修改方法参数。完整逐事件文件在 clean/、noise/、reference/、simulator/；CSV及JSON汇总与报告同目录。</p>',
        '<p>全部结果仅针对这一模型、这一合成数据版本、这套参考/替换与噪声设置。各表95%区间是逐比较的名义区间，未作多重比较校正；预算4为主要展示，其余预算/分组为辅助探索。不能据此宣称某方法在所有任务上最好、解释揭示真实电网原因，或解释已改善工程师决策。访谈属于独立的需求研究，未在本实验中捏造或替代。</p>',
        '<h2>来源</h2><ul><li><a href="https://arxiv.org/abs/1602.04938">Ribeiro et al., LIME 原论文</a></li><li><a href="https://proceedings.mlr.press/v70/sundararajan17a.html">Sundararajan et al., Integrated Gradients 原论文</a></li><li><a href="https://arxiv.org/abs/1311.2901">Zeiler & Fergus, 遮挡/消融方法背景</a></li><li><a href="https://cms-cdn.selinc.com/assets/Literature/Publications/Technical%20Papers/7142_PowerSwing_BK_20230914_Web.pdf?v=20250128-012342">SEL：Power-Swing Detection Logic for Systems With Low Inertia</a></li><li><a href="https://techdoc.relays.protection-control.abb/r/REC615-and-RER615-Technical-Manual/2.0/en-US/Application?contentId=dBaWLPYCbMA~0uwh6ouqBg">ABB REC615/RER615 技术手册：频率保护</a></li><li><a href="https://github.com/hail-lab/power-grid-fault-benchmark">上游生成器与checkpoint</a></li></ul></html>']
    (OUT/'report.html').write_text('\n'.join(parts),encoding='utf-8')


def main():
    audit=audit_completeness();clean=load_records('clean')
    result=dict(protocol=read(OUT/'protocol.json'),validation=read(OUT/'validation.json'),audit=audit,
        clean=aggregate_clean(clean),noise=aggregate_noise(clean),physics=aggregate_physics(clean),additional=aggregate_additional(clean))
    save(OUT/'summary.json',result)
    flatten_csv(OUT/'faithfulness.csv',result['clean']['faithfulness'])
    flatten_csv(OUT/'noise_stability.csv',result['noise']['stability'])
    flatten_csv(OUT/'noise_performance.csv',result['noise']['performance'])
    flatten_csv(OUT/'physics.csv',result['physics']['summary'])
    flatten_csv(OUT/'comparison_for_slides.csv',[dict(method=r['method'],group=r['group'],n=r['eligible'],
        top_drop=r['top_delta']['mean'],random_drop=r['random_delta']['mean'],near_zero_drop=r['near_zero_delta']['mean'],
        top_minus_random=r['top_minus_random']['mean'],ci95_low=r['top_minus_random']['ci95'][0],
        ci95_high=r['top_minus_random']['ci95'][1],win_percent=r['win_rate']*100)
        for r in result['clean']['faithfulness'] if r['pair']=='main' and r['k']==4])
    plots(result,clean);report(result)
    save(OUT/'completion_audit.json',audit)
    print('REPORT COMPLETE',OUT/'report.html',flush=True)


if __name__=='__main__':main()

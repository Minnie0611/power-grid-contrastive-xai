"""Export verified numerical evidence and diagnostic cases, not report prose.

Extreme cases are explicitly post-hoc diagnostic selections. They never replace
the complete cohort statistics or imply that the gallery is representative.
"""
import csv
import hashlib
import html
import itertools
import json
import shutil
from datetime import datetime,timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from xai_study import ROOT,OUT,SEED,NAMES,read,save
from xai_methods import METHODS,compare_maps

DEST=ROOT/'draft_materials'


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path,rows,fields=None,preserve_by=(),preserve_fields=()):
    rows=list(rows);path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and preserve_by:
        with path.open(encoding='utf-8-sig',newline='') as stream:
            previous={tuple(str(r[k]) for k in preserve_by):r for r in csv.DictReader(stream)}
        for row in rows:
            old=previous.get(tuple(str(row[k]) for k in preserve_by),{})
            for field in preserve_fields:
                if field in old:row[field]=old[field]
    if fields is None:fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def check_evidence():
    verification=read(OUT/'verification.json')
    if not verification['passed']:raise RuntimeError('Study verification did not pass.')
    for name,key in [('report.html','report_sha256'),('summary.json','summary_sha256')]:
        if digest(OUT/name)!=verification[key]:raise RuntimeError('Verified artifact changed: '+name)
    protocol=read(OUT/'protocol.json')
    for name,key in [('rebuild_experiments.py','generator_sha256'),('xai_methods.py','methods_sha256'),('xai_study.py','runner_sha256')]:
        if digest(ROOT/name)!=protocol[key]:raise RuntimeError('Frozen implementation changed: '+name)
    return protocol


def choose_cases(clean,references,noisy):
    main=[r for r in clean if r['pair']=='main'];cases=[]
    failures=[]
    for r in main:
        for method in METHODS:
            b=next(b for b in r['faithfulness'][method] if b['k']==4)
            if b['available'] and b['top_minus_random']<=0:
                failures.append(dict(event_id=r['event_id'],method=method,**{k:b[k] for k in ['top_delta','random_mean','near_zero_delta','top_minus_random']}))
    if failures:
        worst=min(failures,key=lambda r:(r['top_minus_random'],r['event_id'],r['method']))
        cases.append(dict(kind='h1_nonpositive',event_id=worst['event_id'],method=worst['method'],
            selection='minimum Top-minus-Random at budget4 over all main-pair method/event records; ties by event ID then method',
            selected_metric=worst['top_minus_random'],post_hoc=True))
    candidates=[r for r in main if r['group']=='correct']
    def disagreement(r):
        return float(np.mean([compare_maps(np.asarray(r['maps'][a]),np.asarray(r['maps'][b]))['top_jaccard'] for a,b in itertools.combinations(METHODS,2)]))
    selected=min(candidates,key=lambda r:(disagreement(r),r['event_id']))
    cases.append(dict(kind='method_disagreement',event_id=selected['event_id'],
        selection='minimum mean pairwise positive-Top4 Jaccard among correct main-pair events; tie by event ID',
        selected_metric=disagreement(selected),post_hoc=True))
    candidates=[]
    for r in references:
        if r['pair']!='main':continue
        for alt in r['alternatives']:
            score=float(np.mean([alt['agreement'][m]['top_jaccard'] for m in METHODS]))
            candidates.append((score,r['event_id'],alt['reference_id'],alt))
    score,event,ref,alt=min(candidates,key=lambda row:row[:3])
    cases.append(dict(kind='reference_change',event_id=event,reference_id=ref,
        selection='minimum mean three-method Top4 Jaccard for an alternative reference in the fixed main-pair reference subset; ties by event ID/reference ID',
        selected_metric=score,post_hoc=True,variant=alt))
    candidates=[r for r in noisy if r['unchanged']]
    def noise_score(r):return float(np.mean([r['stability'][m]['top_jaccard'] for m in METHODS]))
    selected=min(candidates,key=lambda r:(noise_score(r),r['event_id'],r['repeat']))
    cases.append(dict(kind='unchanged_prediction_low_noise',event_id=selected['event_id'],repeat=selected['repeat'],
        selection='minimum mean three-method Top4 Jaccard among unchanged-prediction low-noise realizations; ties by event ID/noise repeat',
        selected_metric=noise_score(selected),post_hoc=True,variant=selected))
    confused=[r for r in main if r['group']=='confused']
    if confused:
        selected=min(confused,key=lambda r:r['event_id'])
        cases.append(dict(kind='confused_prediction',event_id=selected['event_id'],
            selection='smallest event ID among all main-pair confusion cases',selected_metric=None,post_hoc=True))
    return cases,failures


def draw_case(path,x,reference,record,maps,label):
    fig,axes=plt.subplots(7,1,figsize=(10,12),layout='constrained',gridspec_kw={'height_ratios':[1,1,1,1,1.2,1.2,1.2]})
    time=np.arange(500)
    for c,name in enumerate(['Va (V)','Vb (V)','Vc (V)','Frequency (Hz)']):
        axes[c].plot(time,x[:,c],lw=.65,label='Input',color='#2563eb')
        axes[c].plot(time,reference[:,c],lw=.5,alpha=.5,label='Reference',color='#64748b')
        axes[c].set(ylabel=name,xlim=(0,500));axes[c].grid(alpha=.1)
    axes[0].legend(loc='upper right',fontsize=8,ncol=2)
    for ax,method in zip(axes[4:],METHODS):
        grid=np.asarray(maps[method]).reshape(4,10);limit=max(abs(grid).max(),1e-8)
        im=ax.imshow(grid,cmap='RdBu_r',vmin=-limit,vmax=limit,aspect='auto',extent=(0,500,3.5,-.5))
        ax.set(title=method,yticks=range(4),yticklabels=['Va','Vb','Vc','Freq'])
        fig.colorbar(im,ax=ax,label='Signed contribution',pad=.01)
    axes[-1].set_xlabel('Time (nominal ms; 50-sample attribution windows)')
    fig.suptitle(f"{label} | event {record['event_id']} | true={NAMES[record['truth']]}\nFixed target: {NAMES[record['p']]} minus {NAMES[record['q']]}",fontsize=11)
    fig.savefig(path,dpi=140);plt.close(fig)


def draw_curves(path,record):
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
    for ax,method in zip(axes,METHODS):
        rows=[b for b in record['faithfulness'][method] if b['available']];ks=[b['k'] for b in rows]
        for key,label,color in [('top_delta','Top positive','#c2410c'),('random_mean','Random mean','#2563eb'),('near_zero_delta','Near-zero','#64748b')]:
            ax.plot(ks,[b[key] for b in rows],'o-',label=label,color=color)
        ax.set(title=method,xlabel='Replaced units',ylabel='F(original) - F(replaced)',xticks=ks)
        ax.axhline(0,color='black',lw=.6);ax.grid(alpha=.15)
    axes[0].legend(fontsize=8);fig.suptitle(f"Diagnostic event {record['event_id']} | all recorded budgets")
    fig.savefig(path,dpi=160);plt.close(fig)


def source_cards():
    path=ROOT.parent/'6002_AnalysisEventReports_WPRC-1989_Web.pdf'
    if not path.exists():return []
    common=dict(source_title='Analysis of Event Reports',authors='Jeff Roberts; Edmund O. Schweitzer III',
        edition='Revised April 1991; originally presented October 1989',source_path=str(path),sha256=digest(path),
        evidence_type='practitioner-authored field-event case report',student_interpretation='',
        validated_decision_benefit='not measured by this project')
    return [dict(**common,pdf_page=2,locator='EVENT REPORT RECORDING EQUIPMENT, opening sentence',
        exact_excerpt='Data stored before, during, and after a system disturbance or fault',
        student_question='What time context does this source ask an engineer to inspect? Relate it to a specific review decision.'),
        dict(**common,pdf_page=3,locator='Reporting list, item 2',
        exact_excerpt='Prefault, fault, and post-fault voltages and currents',
        student_question='Which signals in this source are absent from our four-channel dataset? What limits does that impose?'),
        dict(**common,pdf_page=4,locator='EVENT REPORT EXAMPLES, Example 1 heading',
        exact_excerpt='Incorrect AC Wiring',
        student_question='Read the whole case: what engineering decision was supported by the recorded signals? Do not equate that with our model task.')]


def main():
    protocol=check_evidence();DEST.mkdir(exist_ok=True);example_dir=DEST/'examples';example_dir.mkdir(exist_ok=True)
    clean=[read(f) for f in sorted((OUT/'clean').glob('*.json'))]
    refs=[read(f) for f in sorted((OUT/'reference').glob('*.json'))]
    noisy=[read(f) for f in sorted((OUT/'noise').glob('low_*.json'))]
    selected,failures=choose_cases(clean,refs,noisy);lookup={r['event_id']:r for r in clean}
    with np.load(ROOT/'data/clean/contrastive_dataset.npz') as data:
        raw,labels=data['raw'],data['labels']
    assets=[];case_rows=[];top_rows=[]
    for case in selected:
        r=lookup[case['event_id']];x=raw[r['event_id']];reference=raw[r['references'][0]]
        name=case['kind'];image=f'examples/{name}_baseline.png'
        draw_case(DEST/image,x,reference,r,r['maps'],name+' / baseline');assets.append(image)
        if name=='h1_nonpositive':
            curve=f'examples/{name}_curves.png';draw_curves(DEST/curve,r);assets.append(curve)
            write_csv(example_dir/'h1_nonpositive_curves.csv',[
                dict(method=m,**{k:b[k] for k in ['k','top_delta','random_mean','near_zero_delta','top_minus_random']})
                for m in METHODS for b in r['faithfulness'][m] if b['available']])
        if name in ('reference_change','unchanged_prediction_low_noise'):
            variant=case['variant']
            if name=='reference_change':
                changed=x;new_reference=raw[case['reference_id']]
            else:
                rng=np.random.default_rng(np.random.SeedSequence([SEED,r['event_id'],case['repeat'],917]))
                changed=x+rng.normal(size=(500,4)).astype(np.float32)*np.asarray(protocol['noise']['scale_V_V_V_Hz'],np.float32)*protocol['noise']['levels']['low']
                new_reference=reference
            variant_image=f'examples/{name}_changed.png'
            draw_case(DEST/variant_image,changed,new_reference,r,variant['maps'],name+' / changed');assets.append(variant_image)
        for method in METHODS:
            b=next(b for b in r['faithfulness'][method] if b['k']==4)
            if not b['available']:continue
            for rank,unit in enumerate(b['top_units'],1):
                c,segment=divmod(unit,10)
                top_rows.append(dict(case=name,condition='baseline',event_id=r['event_id'],method=method,rank=rank,channel=['Va','Vb','Vc','frequency'][c],
                    start_sample=segment*50,end_sample_exclusive=(segment+1)*50,signed_contribution=r['maps'][method][unit]))
        row={k:v for k,v in case.items() if k!='variant'}
        row.pop('reference_id',None)
        row.update(truth=r['truth'],p=r['p'],q=r['q'],reference_id=row.get('reference_id',r['references'][0]),
                   original_F=r['original_F'],group=r['group'],baseline_image=image)
        row['baseline_reference_id']=r['references'][0]
        row['changed_reference_id']=case.get('reference_id',r['references'][0]) if name in ('reference_change','unchanged_prediction_low_noise') else ''
        case_rows.append(row)
    write_csv(DEST/'selected_cases.csv',case_rows)
    write_csv(DEST/'all_h1_nonpositive_cases.csv',failures,['event_id','method','top_delta','random_mean','near_zero_delta','top_minus_random'])
    write_csv(DEST/'top_units.csv',top_rows)
    performance=read(OUT/'noise/performance_low_0.json')['events'];eligible={r['event_id']:r for r in clean}
    write_csv(DEST/'sample_flow.csv',[dict(event_id=e['event_id'],truth=e['truth'],prediction=e['clean_prediction'],
        included=e['event_id'] in eligible,pair=eligible[e['event_id']]['pair'] if e['event_id'] in eligible else '',
        group=eligible[e['event_id']]['group'] if e['event_id'] in eligible else '',
        exclusion_reason='' if e['event_id'] in eligible else ('prediction_outside_true_pair' if e['truth'] in [1,2,3,5] else 'true_class_outside_study_pairs')) for e in performance])
    timeline=[]
    for relative in ['pilot/decision_log.json','pilot_v2/decision_log.json','h1_single_sample/decision_log.json','h1_test10pct/decision_log.json',
                     'full_comparison/protocol_initial_preflight.json','full_comparison/protocol.json','full_comparison/physics_voltage_probe_protocol.json']:
        path=ROOT/'outputs_contrastive'/relative
        if path.exists():
            value=read(path)
            timeline.append(dict(artifact=relative,recorded_timestamp=value.get('timestamp_utc',value.get('created_utc','not recorded in source')),
                sha256=digest(path),post_hoc=value.get('post_hoc',False),reconstructed_now=value.get('reconstructed_now',False)))
    write_csv(DEST/'decision_timeline.csv',timeline)
    cards=source_cards()
    card_fields=list(cards[0]) if cards else ['source_title','pdf_page','locator','exact_excerpt','student_interpretation']
    write_csv(DEST/'practitioner_source_cards.csv',cards,card_fields,
        preserve_by=('source_title','pdf_page','locator'),preserve_fields=('student_interpretation',))
    tasks=[dict(section=section,student_question=question,student_response='') for section,question in [
        ('Data / Model / Stakeholder / Decision','State each element and the actual review decision. Which decisions does the model not support?'),
        ('Stakeholder evidence','Check the cited practitioner pages and explain the evidence-to-requirement mapping in your own words. No fabricated interviews.'),
        ('Multiple methods','Use one exported disagreement case: where do the methods disagree, and what mechanisms could explain that?'),
        ('Failed or abandoned explanations','Read the full curves of the exported non-positive case. Which test failed? If no method was actually abandoned, do not invent one.'),
        ('Faithfulness / chronology','Separate the proposal hypothesis, initial IG pilot, comparative protocol and post-hoc probe; do not backdate a preregistration.'),
        ('Usefulness','What can practitioner evidence support, and what decision benefit has not been measured?'),
        ('Physical consistency','Distinguish generator support overlap, model faithfulness and real-world physics. Explain limitations with evidence.'),
        ('AI-use reflection','Describe the actual AI involvement in implementation, debugging, exports and prior interpretations. Confirm the allowed scope with the instructor; do not describe all assistance as merely debugging.'),
        ('Report authorship','Write your own analysis and report prose. The existing machine-generated HTML is an experiment record, not student-authored submission text.')]]
    write_csv(DEST/'student_writing_tasks.csv',tasks,preserve_by=('section',),preserve_fields=('student_response',))
    audit=[dict(component=component,status=status,evidence=evidence) for component,status,evidence in [
        ('Three methods','verified_computational_evidence','frozen protocol; full clean/noise results; verification.json'),
        ('Faithfulness test','verified_computational_evidence_exploratory','all cohorts, paired controls, logged chronology; prior pilot was viewed'),
        ('Noise robustness','verified_computational_evidence','2142 main-pair realizations; 6750 full-cohort predictions'),
        ('Domain grounding','verified_computational_evidence','recorded expectations; per-event generator support; controlled shift/strength tests'),
        ('Where methods disagree','case_material_available_human_reasoning_required','selected_cases.csv; examples; top_units.csv'),
        ('Failed or abandoned explanations','case_material_available_human_discussion_required','all_h1_nonpositive_cases.csv; full-budget case curves'),
        ('Stakeholder evidence','source_excerpts_available_human_mapping_required' if cards else 'source_missing_human_evidence_required','practitioner_source_cards.csv; verify whole source pages'),
        ('Improved decision usefulness','not_empirically_measured','no user study or decision-benefit validation; state the limitation'),
        ('Report prose / analysis','human_authorship_required','course AI-use rule; student_writing_tasks.csv'),
        ('AI-use reflection','human_completion_and_policy_confirmation_required','truthful disclosure of actual assistance'),
        ('Reproduction entry point','provided','python run_xai.py --all / --draft-only / --verify-only')]]
    write_csv(DEST/'requirements_audit.csv',audit)
    for name in ['protocol.json','physics_expectations.json','verification.json','environment.json','comparison_for_slides.csv','noise_performance.csv','noise_stability.csv','physics.csv']:
        shutil.copyfile(OUT/name,DEST/name)
    figures=DEST/'figures';figures.mkdir(exist_ok=True)
    for source in (OUT/'figures').glob('*.png'):shutil.copyfile(source,figures/source.name)
    save(DEST/'selection_protocol.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),
        selection_post_hoc=True,representative_sample=False,affects_cohort_statistics=False,
        cases=case_rows,distinct_event_ids=sorted({r['event_id'] for r in case_rows}),
        main_pair_events=sum(r['pair']=='main' for r in clean),
        correct_main_candidates=sum(r['pair']=='main' and r['group']=='correct' for r in clean),
        unchanged_low_noise_candidates=sum(r['unchanged'] for r in noisy),
        reference_alternatives=sum(len(r['alternatives']) for r in refs if r['pair']=='main')))
    index=['<!doctype html><meta charset="utf-8"><title>Draft evidence index</title>',
        '<style>body{max-width:1000px;margin:30px auto;font:16px/1.6 system-ui}img{max-width:100%}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:7px}</style>',
        '<h1>Draft evidence index / 初稿素材索引</h1>',
        '<p>Numerical exports and post-hoc diagnostic cases. Not a report draft or student analysis. Case selection rules are recorded; gallery cases are not a representative sample.</p>',
        '<ul>'+''.join(f'<li><a href="{name}">{name}</a></li>' for name in ['requirements_audit.csv','student_writing_tasks.csv','practitioner_source_cards.csv','sample_flow.csv','selected_cases.csv','all_h1_nonpositive_cases.csv','decision_timeline.csv','comparison_for_slides.csv'])+'</ul>']
    for row in case_rows:
        index.extend([f"<h2>{html.escape(row['kind'])} | event {row['event_id']}</h2>",f"<p>Selection: {html.escape(row['selection'])}</p>"])
        index.extend(f'<img src="{asset}" alt="{html.escape(asset)}">' for asset in assets if asset.startswith('examples/'+row['kind']+'_'))
    (DEST/'index.html').write_text('\n'.join(index),encoding='utf-8')
    files=sorted(p for p in DEST.rglob('*') if p.is_file() and p.name not in ('manifest.json','readiness_check.json'))
    save(DEST/'manifest.json',dict(source_summary_sha256=digest(OUT/'summary.json'),source_verification_sha256=digest(OUT/'verification.json'),
        files=[dict(path=p.relative_to(DEST).as_posix(),sha256=digest(p),bytes=p.stat().st_size) for p in files],
        experimental_settings_changed=False,report_prose_generated=False))
    print('DRAFT EVIDENCE COMPLETE',DEST/'index.html',flush=True)


if __name__=='__main__':main()

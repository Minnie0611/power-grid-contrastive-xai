"""Validate exported draft evidence without claiming a completed course report."""
import csv
import hashlib
import json
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

ROOT=Path(__file__).resolve().parent
DEST=ROOT/'draft_materials'
OUT=ROOT/'outputs_contrastive/full_comparison'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))


def validate():
    manifest=read(DEST/'manifest.json');root=DEST.resolve()
    for entry in manifest['files']:
        path=(DEST/entry['path']).resolve()
        assert path.is_relative_to(root) and path.is_file(),entry['path']
        assert digest(path)==entry['sha256'],entry['path']
    assert digest(OUT/'summary.json')==manifest['source_summary_sha256']
    assert digest(OUT/'verification.json')==manifest['source_verification_sha256']
    assert manifest['experimental_settings_changed'] is False
    assert manifest['report_prose_generated'] is False
    class Links(HTMLParser):
        def __init__(self):super().__init__();self.targets=[]
        def handle_starttag(self,tag,attrs):
            attrs=dict(attrs)
            if tag=='img':self.targets.append(attrs['src'])
            if tag=='a':self.targets.append(attrs['href'])
    parser=Links();parser.feed((DEST/'index.html').read_text(encoding='utf-8'))
    assert all((DEST/path).is_file() for path in parser.targets)
    protocol=read(OUT/'protocol.json');flow=rows(DEST/'sample_flow.csv')
    assert len(flow)==750 and len({r['event_id'] for r in flow})==750
    assert {int(r['event_id']) for r in flow}==set(protocol['sample_ids'])
    clean={int(path.stem):read(path) for path in (OUT/'clean').glob('*.json')}
    assert sum(r['included']=='True' for r in flow)==len(clean)==476
    expected={}
    for event,record in clean.items():
        if record['pair']!='main':continue
        for method in ['IG','LIME','Occlusion']:
            b=next(v for v in record['faithfulness'][method] if v['k']==4)
            if b['available'] and b['top_minus_random']<=0:expected[(event,method)]=b['top_minus_random']
    exported=rows(DEST/'all_h1_nonpositive_cases.csv')
    actual={(int(r['event_id']),r['method']):float(r['top_minus_random']) for r in exported}
    assert actual==expected
    cases=rows(DEST/'selected_cases.csv');selection=read(DEST/'selection_protocol.json')
    assert selection['selection_post_hoc'] and not selection['representative_sample']
    assert not selection['affects_cohort_statistics']
    for case in cases:
        record=clean[int(case['event_id'])]
        assert int(case['baseline_reference_id'])==record['references'][0]
        assert case['post_hoc']=='True'
        if case['kind']=='reference_change':
            assert int(case['changed_reference_id']) in record['references'][1:]
    source_cards=rows(DEST/'practitioner_source_cards.csv')
    for card in source_cards:
        assert Path(card['source_path']).is_file() and digest(card['source_path'])==card['sha256']
        assert card['student_interpretation']==''
    result=dict(computational_evidence_ready=True,complete_course_submission=False,
        source_manifest_sha256=digest(DEST/'manifest.json'),
        manifest_files_verified=len(manifest['files']),sample_rows=750,main_pair_events=238,control_pair_events=238,
        all_nonpositive_h1_records_verified=len(exported),failure_counts=dict(Counter(r['method'] for r in exported)),
        diagnostic_categories=len(cases),distinct_example_events=len({r['event_id'] for r in cases}),
        source_cards=len(source_cards),linked_assets_verified=len(parser.targets),
        manual_components=['student-authored report analysis/prose','stakeholder evidence-to-decision reasoning',
                           'failed-case interpretation','truthful AI-use reflection and policy confirmation'],
        note='This checks evidence availability and provenance, not grades, empirical usefulness, or authorship compliance.')
    return result


if __name__=='__main__':
    result=validate()
    (DEST/'readiness_check.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))

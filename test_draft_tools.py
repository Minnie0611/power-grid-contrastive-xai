"""Checks for reconstruction provenance and non-fabricated case selection."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from prepare_xai_inputs import ensure_sample,fixed_sample
from xai_draft_materials import choose_cases,write_csv
from xai_methods import METHODS


class DraftToolsChecks(unittest.TestCase):
    def setUp(self):
        self.labels=np.repeat(np.arange(6),[10000,8000,8000,8000,8000,8000])
        np.random.default_rng(4).shuffle(self.labels)

    def test_reconstruction_keeps_heldout_distribution_and_provenance(self):
        selected=fixed_sample(self.labels)
        _,test=train_test_split(np.arange(50000),test_size=.15,random_state=42,stratify=self.labels)
        self.assertTrue(set(selected)<=set(test))
        self.assertEqual(len(set(selected)),750)
        np.testing.assert_array_equal(np.bincount(self.labels[selected]),[150,120,120,120,120,120])
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'decision_log.json'
            self.assertEqual(ensure_sample(path,self.labels),'reconstructed_now')
            saved=json.loads(path.read_text())
            self.assertTrue(saved['reconstructed_now'])
            self.assertTrue(saved['not_a_historical_preregistration'])
            original=path.read_bytes()
            self.assertEqual(ensure_sample(path,self.labels),'validated_existing')
            self.assertEqual(path.read_bytes(),original)
            saved['selected_ids'][0]=-1;path.write_text(json.dumps(saved))
            with self.assertRaises(RuntimeError):ensure_sample(path,self.labels)

    def test_case_gallery_excludes_flips_and_does_not_invent_failures(self):
        maps={m:np.linspace(-1,1,40).tolist() for m in METHODS}
        clean=[]
        for event,group,delta in [(10,'correct',-1.),(20,'correct',1.),(30,'confused',2.)]:
            values={m:list(v) for m,v in maps.items()}
            if event==20:values['LIME']=list(reversed(values['LIME']))
            clean.append(dict(event_id=event,pair='main',group=group,maps=values,
                faithfulness={m:[dict(k=4,available=True,top_delta=delta,random_mean=0.,near_zero_delta=0.,top_minus_random=delta)] for m in METHODS}))
        references=[dict(pair='main',event_id=10,alternatives=[dict(reference_id=100,agreement={m:dict(top_jaccard=.2) for m in METHODS})])]
        noise=[dict(event_id=10,repeat=0,unchanged=True,stability={m:dict(top_jaccard=.5) for m in METHODS}),
               dict(event_id=20,repeat=1,unchanged=True,stability={m:dict(top_jaccard=.1) for m in METHODS}),
               dict(event_id=30,repeat=0,unchanged=False)]
        cases,failures=choose_cases(clean,references,noise)
        chosen={r['kind']:r['event_id'] for r in cases}
        self.assertEqual(chosen['h1_nonpositive'],10)
        self.assertEqual(chosen['method_disagreement'],20)
        self.assertEqual(chosen['unchanged_prediction_low_noise'],20)
        self.assertEqual(chosen['confused_prediction'],30)
        self.assertTrue(all(r['top_minus_random']<=0 for r in failures))
        for record in clean:
            for method in METHODS:record['faithfulness'][method][0]['top_minus_random']=1.
        cases,failures=choose_cases(clean,references,noise)
        self.assertFalse(failures)
        self.assertNotIn('h1_nonpositive',[r['kind'] for r in cases])

    def test_export_preserves_student_responses(self):
        import csv
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'writing.csv'
            write_csv(path,[dict(section='Stakeholder',student_response='My own notes')])
            write_csv(path,[dict(section='Stakeholder',student_response='')],
                preserve_by=('section',),preserve_fields=('student_response',))
            with path.open(encoding='utf-8-sig',newline='') as stream:
                self.assertEqual(next(csv.DictReader(stream))['student_response'],'My own notes')


if __name__=='__main__':unittest.main()

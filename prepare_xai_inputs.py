"""Prepare/check deterministic inputs without requiring the old pilot runs.

Any missing legacy sample file is explicitly labeled a present-day
reconstruction, not backdated or presented as a preregistration.
"""
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from contrastive_xai import ROOT, upstream_definitions


def fixed_sample(labels):
    if len(labels) != 50000 or not np.array_equal(np.bincount(labels, minlength=6), [10000,8000,8000,8000,8000,8000]):
        raise ValueError('Expected the released 50,000-event class distribution.')
    _, test = train_test_split(np.arange(len(labels)), test_size=.15, random_state=42, stratify=labels)
    selected, _ = train_test_split(test, train_size=750, random_state=20261109, stratify=labels[test])
    return selected


def ensure_sample(path, labels, check_only=False):
    path=Path(path); expected=fixed_sample(labels).tolist()
    if path.exists():
        saved=json.loads(path.read_text(encoding='utf-8'))
        if saved['selected_ids'] != expected:
            raise RuntimeError('Existing sample differs; refusing to replace its selection.')
        return 'validated_existing'
    if check_only:
        raise FileNotFoundError('Missing sample manifest; run prepare_xai_inputs.py without --check-only.')
    path.parent.mkdir(parents=True, exist_ok=True)
    payload=dict(selected_ids=expected,seed=20261109,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        reconstructed_now=True,not_a_historical_preregistration=True,
        provenance='Reconstructed from the documented stratified test-sampling algorithm; no prior H1 execution or historical date is claimed.')
    path.write_text(json.dumps(payload,indent=2),encoding='utf-8')
    return 'reconstructed_now'


def prepare(check_only=False):
    source_hash=hashlib.sha256((ROOT/'rebuild_experiments.py').read_bytes()).hexdigest()
    cache=ROOT/'data/clean/contrastive_dataset.npz'
    if not cache.exists():
        if check_only:raise FileNotFoundError('Missing dataset cache; run prepare_xai_inputs.py.')
        _,raw,labels=upstream_definitions()['generate_dataset'](50000,global_seed=0)
        cache.parent.mkdir(parents=True,exist_ok=True)
        temporary=cache.with_suffix('.npz.tmp')
        with temporary.open('wb') as stream:
            np.savez(stream,raw=raw,labels=labels,source_hash=source_hash)
        os.replace(temporary,cache)
    with np.load(cache) as data:
        if str(data['source_hash'])!=source_hash:raise RuntimeError('Dataset/generator hash mismatch.')
        raw,labels=data['raw'],data['labels']
        if raw.shape!=(50000,500,4) or raw.dtype!=np.float32:
            raise RuntimeError('Unexpected cached waveform shape/dtype.')
        status=ensure_sample(ROOT/'outputs_contrastive/h1_test10pct/decision_log.json',labels,check_only)
        selected=fixed_sample(labels)
        if not np.isfinite(raw[selected]).all():raise RuntimeError('Non-finite sampled waveform.')
    return dict(cache_shape=[50000,500,4],sample_size=750,sample_status=status,source_sha256=source_hash)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only',action='store_true')
    print(json.dumps(prepare(parser.parse_args().check_only),indent=2))

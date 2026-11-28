"""The prepared external-evaluation pipeline must reproduce development preprocessing exactly (tested on a
DEVELOPMENT MIT-BIH record; INCART is not read)."""
import json
import sys
from collections import Counter

import numpy as np
import pytest

from ecgml.common import ROOT
from ecgml.p4engine import P4, P4Inputs, build_data, load_data, load_experiment, preprocess_for
from ecgml.preprocess import load_lead, repair_invalid

sys.path.insert(0, str(ROOT / 'scripts'))
import phase4_external_eval as ext  # noqa: E402


def test_incart_mapping_adds_only_documented_symbols():
    classes, mapping = ext.incart_label_map()
    assert mapping['n'] == 'N' and mapping['B'] == 'N'
    from ecgml.labels import LabelMap
    lm = LabelMap()
    base = {s: lm.classes[i] for s, i in lm.symbol_to_index.items()}
    assert {k: v for k, v in mapping.items() if k not in ('n', 'B')} == base


def test_external_pipeline_reproduces_development_inputs_and_predictions():
    cand = load_experiment('E602')
    final = P4 / 'final' / 'E602'
    if not (final / 's42.pt').exists():
        pytest.skip('final E602 models not trained')
    data, pre_dev = load_data(build_data(cand))
    pre = preprocess_for(cand['data'])
    assert pre == pre_dev
    record = '101'  # development (training-partition) record
    raw, samples, symbols = load_lead(record, pre)
    x, _ = repair_invalid(raw)
    classes, mapping = ext.incart_label_map()
    out = ext.process_record(x, samples, symbols, record, record, pre, cand, classes, mapping, Counter())
    m = data['record'] == record
    idx = np.searchsorted(out['sample'], data['sample'][m])
    assert np.array_equal(out['sample'][idx], data['sample'][m])
    for k in ('windows_mv', 'timing', 'rr2', 't2_z', 't2_ptp', 't2_valid', 't2_extra', 'y'):
        assert np.array_equal(out[k][idx], data[k][m]), k
    members = [{'weights': f'phase4/final/E602/s{s}.pt', 'meta': f'phase4/final/E602/s{s}.json'} for s in cand['seeds']]
    sub = {k: v[idx] for k, v in out.items()}
    probs = ext.predict_members(sub, members, pre, cand)
    assert len(probs) == 3 and all(np.isfinite(p).all() and p.shape == (len(idx), 5) for p in probs)
    meta = json.loads((final / 's42.json').read_text())
    dev = {k: v[m] for k, v in data.items()}
    inp = P4Inputs.__new__(P4Inputs)
    inp.pre, inp.blocks, inp.channels = pre, cand['inputs']['side_blocks'], cand['inputs']['channels']
    inp.names, inp.columns, inp.use_waveform = meta['input_names'], list(range(len(meta['input_names']))), True
    inp.mean, inp.std = np.asarray(meta['side_mean'], np.float32), np.asarray(meta['side_std'], np.float32)
    a = inp.tensors(sub)
    b = inp.tensors(dev)
    assert all(np.array_equal(u.numpy(), v.numpy()) for u, v in zip(a, b))


def test_guard_refuses_without_frozen_candidate(monkeypatch, tmp_path):
    monkeypatch.setattr(ext, 'FROZEN', tmp_path / 'missing.json')
    with pytest.raises(SystemExit):
        ext.check_frozen()

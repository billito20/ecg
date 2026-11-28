import json

import pytest

from ecgml.labels import LabelMap

EXPECTED = {'N': 'NLRej', 'S': 'AaJS', 'V': 'VE', 'F': 'F', 'Q': '/fQ'}


def test_exact_aami_mapping():
    lm = LabelMap()
    assert lm.classes == ['N', 'S', 'V', 'F', 'Q']
    mapped = {s: lm.classes[i] for s, i in lm.symbol_to_index.items()}
    assert mapped == {s: c for c, symbols in EXPECTED.items() for s in symbols}


@pytest.mark.parametrize('symbol', ['!', 'x', '|', '~', '+', '"', '[', ']'])
def test_non_beats_are_excluded_not_mapped(symbol):
    lm = LabelMap()
    assert not lm.is_beat(symbol)
    assert lm.exclusion_reason(symbol) == 'excluded_symbol'


def test_unknown_symbol_is_reported_not_assigned():
    lm = LabelMap()
    assert lm.exclusion_reason('?') == 'unmapped_symbol'
    assert lm.summarize(['N', '?', '+'])['unmapped_symbols'] == {'?': 1}


def test_every_symbol_in_database_is_mapped_or_explicitly_excluded(audit_path):
    audit = json.loads(audit_path.read_text())
    unmapped = {r['record']: r['aami']['unmapped_symbols'] for r in audit['records'] if r['aami']['unmapped_symbols']}
    assert unmapped == {}

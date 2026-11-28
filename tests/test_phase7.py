"""Phase-7 additions: opt-in channel/gain hooks leave the default path unchanged; the validity switch is causal;
rr_ref uses no future beats and keeps an abrupt run premature while following a gradual rate change."""
import numpy as np
import pytest

from ecgml import p7
from ecgml.p4engine import _windows, load_experiment, preprocess_for
from ecgml.p4features import rr_v2
from ecgml.p6template import template_v3
from ecgml.preprocess import bandpass, load_lead, repair_invalid, rr_timing

CFG = load_experiment('E602')
QUARANTINE = dict(CFG['template_v2'], quarantine={'post_gate': [0.85, 1.2], 'next_corr': 0.9})


def test_default_channel_path_is_unchanged():
    pre = preprocess_for(CFG['data'])
    a = load_lead('101', pre)
    b = p7.load_lead_channel('101', pre)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2]


def test_second_channel_and_gain():
    import wfdb
    from ecgml.common import ROOT, load_config
    assert p7.channel_names(['101', '114', '124'], 'second') == {'101': 'V1', '114': 'V5', '124': 'V4'}
    pre = dict(preprocess_for(CFG['data']), channel='second')
    x, _, _ = p7.load_lead_channel('114', pre)
    rec = wfdb.rdrecord(str(ROOT / load_config('data')['raw_dir'] / '114'))
    assert rec.sig_name[0] == 'V5' and np.array_equal(x, rec.p_signal[:, 0])
    base = load_lead('101', preprocess_for(CFG['data']))[0]
    inv = p7.load_lead_channel('101', dict(preprocess_for(CFG['data']), transform={'gain': -1.0}))[0]
    assert np.array_equal(inv, -base)


def test_switch_takes_template_scores_only_where_valid():
    t = np.tile([[0.9, 0.1, 0, 0, 0]], (4, 1))
    f = np.tile([[0.1, 0.9, 0, 0, 0]], (4, 1))
    out = p7.switch_scores(t, f, np.array([True, False, True, False]))
    assert out.argmax(1).tolist() == [0, 1, 0, 1]


def _record(rec):
    pre = preprocess_for(CFG['data'])
    from ecgml.labels import LabelMap
    lm = LabelMap()
    raw, samples, sym = load_lead(rec, pre)
    x, _ = repair_invalid(raw)
    f = bandpass(x, pre)
    bs = samples[np.array([lm.is_beat(s) for s in sym])]
    w, _ = _windows(f, bs, 90, 126, 2, (bs - 90 >= 0) & (bs + 166 <= len(f)))
    return w, rr_v2(bs, 360, CFG['rr_v2']), rr_timing(bs, pre)[:, 0], bs


@pytest.mark.parametrize('rec', ['208', '203'])
def test_template_validity_at_beat_k_ignores_beat_k_and_later(rec):
    """The switch reads t3_valid[k] when classifying beat k: it must not depend on beat k itself or any later beat."""
    w, r2, pre_rr, _ = _record(rec)
    k = 700
    a = template_v3(w, r2, pre_rr, QUARANTINE)[2]
    w2, r22, p2 = w.copy(), r2.copy(), pre_rr.copy()
    w2[k:] = np.random.default_rng(1).normal(size=w2[k:].shape)
    r22[k:], p2[k:] = 0.4, 0.3
    b = template_v3(w2, r22, p2, QUARANTINE)[2]
    assert np.array_equal(a[:k + 1], b[:k + 1])


def test_rr_ref_uses_no_future_beats():
    _, _, _, bs = _record('209')
    a = p7.rr_ref(bs, 360)
    k = 1500
    bs2 = bs.copy()
    bs2[k + 1:] = bs2[k + 1:] + np.cumsum(np.random.default_rng(0).integers(-60, 60, size=len(bs) - k - 1)).clip(-50, None)
    bs2[k + 1:] = np.maximum.accumulate(np.maximum(bs2[k + 1:], bs2[k] + 1))
    b = p7.rr_ref(bs2, 360)
    assert np.array_equal(a[:k + 1], b[:k + 1])


def test_rr_ref_abrupt_run_stays_premature_gradual_change_is_followed():
    fs = 360
    abrupt = np.cumsum(np.r_[0, [360] * 40, [216] * 30])  # 1.0 s, then an abrupt 0.6 s run of 30 beats
    out = p7.rr_ref(abrupt, fs)
    assert np.allclose(out[42:, 0], 0.6, atol=1e-6)  # the reference does not adapt to the run
    assert out[-1, 1] == pytest.approx(30 / 64)
    base = rr_v2(abrupt, fs, CFG['rr_v2'])
    assert base[-1, 0] == pytest.approx(1.0)  # whereas the rr_v2 median has adapted after > 16 run intervals
    ramp = np.cumsum(np.r_[0, np.linspace(360, 216, 120).round()])  # gradual 1.0 -> 0.6 s
    assert p7.rr_ref(ramp, fs)[-1, 0] > 0.9


def test_rr_ref_release_after_long_run():
    fs = 360
    s = np.cumsum(np.r_[0, [360] * 40, [216] * 70])
    out = p7.rr_ref(s, fs)
    assert out[40 + 63, 0] == pytest.approx(0.6) and out[-1, 0] == pytest.approx(1.0)


# ----------------------------------------------------------------------------- round 2 (Amendment 2)
def _synthetic(n=300, seed=0):
    rng = np.random.default_rng(seed)
    t = np.abs(rng.normal(0.8, 0.1, size=(n, 4))).astype(np.float32)
    t[:, 1] = 0.0
    return {'windows_mv': rng.normal(size=(n, 216)).astype(np.float32), 'timing': t,
            'rr2': np.abs(rng.normal(1, 0.1, size=(n, 9))).astype(np.float32)}


def test_rr_only_inputs_ignore_the_waveform_entirely():
    pre = preprocess_for(CFG['data'])
    d = _synthetic()
    inp = p7.P7Inputs(d, pre, {'channels': [], 'side_blocks': ['timing_v1', 'rr_v2']})
    assert not inp.use_waveform and all(p7.p4engine.is_timing_name(n) for n in inp.names)
    d2 = dict(d, windows_mv=np.random.default_rng(9).normal(size=d['windows_mv'].shape).astype(np.float32))
    a, b = inp.tensors(d), inp.tensors(d2)
    assert np.array_equal(a[0].numpy(), b[0].numpy()) and np.array_equal(a[1].numpy(), b[1].numpy())


def test_waveform_only_inputs_contain_no_timing_feature():
    inp = p7.P7Inputs(_synthetic(), preprocess_for(CFG['data']), {'channels': ['beat'], 'side_blocks': ['amplitude']})
    assert inp.use_waveform and not any(p7.p4engine.is_timing_name(n) for n in inp.names)


def test_inputs_with_channels_are_unchanged_by_the_round2_class():
    pre = preprocess_for(CFG['data'])
    d = _synthetic()
    cfg = {'channels': ['beat'], 'side_blocks': ['timing_v1', 'amplitude', 'rr_v2']}
    a, b = p7._ORIG_P4INPUTS(d, pre, cfg).tensors(d), p7.P7Inputs(d, pre, cfg).tensors(d)
    assert np.array_equal(a[0].numpy(), b[0].numpy()) and np.array_equal(a[1].numpy(), b[1].numpy())

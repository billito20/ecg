"""Phase 10 alert policy: legacy behaviour, the revised AFib/PVC policy and event scoring."""

from ecgml.phase10.alerts import LEGACY_AF, PVC_ALERT_PROB, Alerts
from ecgml.phase10.evaluation import _event_overlap

FS = 360
GAP = 5 * FS


def run(policy, windows):
    """windows: sequence of (label, probability, available)."""
    return [policy.rhythm(label, probability, available) for label, probability, available in windows]


AF, NSR, NA = ('AFib', 0.9, True), ('NSR', 0.1, True), (None, None, False)


def test_legacy_policy_treats_unavailable_as_non_af():
    policy = Alerts(**LEGACY_AF)
    events = run(policy, [AF, AF, NA, NA, NA, AF, AF])
    assert events == [None, 'start', None, None, 'end', None, 'start']


def test_legacy_one_window_policy():
    policy = Alerts(af_confirm=1, af_clear=1, af_prob=0.0, af_hold=None)
    assert run(policy, [AF, NSR, AF]) == ['start', 'end', 'start']


def test_revised_needs_four_af_windows_and_mean_probability():
    policy = Alerts()
    low = ('AFib', 0.6, True)
    assert run(policy, [low] * 4) == [None] * 4
    # Mean of the last four: (0.6 * 3 + 0.9) / 4 = 0.675, then (0.6 * 2 + 0.9 * 2) / 4 = 0.75.
    assert run(policy, [AF, AF]) == [None, 'start']


def test_revised_unavailable_windows_hold_state_and_streak():
    policy = Alerts()
    assert run(policy, [AF, AF, NA, AF, AF]) == [None, None, None, None, 'start']
    assert run(policy, [NA] * 23) == [None] * 23
    assert run(policy, [AF]) == [None]
    assert run(policy, [NA] * 24)[-1] == 'end'


def test_revised_clears_after_twelve_available_non_af_windows():
    policy = Alerts()
    run(policy, [AF] * 4)
    events = run(policy, [NSR] * 6 + [NA] * 3 + [NSR] * 6)
    assert events.count('end') == 1 and events[-1] == 'end'


def test_revised_af_window_resets_clear_count():
    policy = Alerts()
    run(policy, [AF] * 4)
    assert 'end' not in run(policy, [NSR] * 11 + [AF] + [NSR] * 11)


def test_other_rhythm_counts_as_available_non_af():
    policy = Alerts()
    run(policy, [AF] * 4)
    assert run(policy, [('Other', None, True)] * 12)[-1] == 'end'


def test_pvc_confident_flag_alerts_at_once():
    policy = Alerts()
    assert policy.pvc(1000, 0.97) is True
    assert policy.pvc(1000 + GAP, 0.99) is False


def test_pvc_low_confidence_single_flag_is_not_notified():
    policy = Alerts()
    assert policy.pvc(1000, 0.94) is False
    assert policy.pvc(1000 + GAP + 1, 0.94) is False


def test_pvc_second_flag_confirms_low_confidence_cluster():
    policy = Alerts()
    assert policy.pvc(1000, 0.94) is False
    assert policy.pvc(1000 + GAP, 0.94) is True
    assert policy.pvc(1000 + 2 * GAP, 0.99) is False


def test_pvc_default_probability_keeps_reference_fixture_behaviour():
    policy = Alerts()
    assert policy.pvc(1000) is True
    assert policy.pvc(1000 + GAP + 1) is True


def test_ungated_family_alerts_on_every_new_cluster():
    policy = Alerts(pvc_prob=PVC_ALERT_PROB['svm'])
    assert policy.pvc(1000, 0.3) is True
    assert policy.pvc(1000 + GAP + 1, 0.3) is True


def test_event_overlap_scoring():
    reference = [(100, 200), (210, 400), (1000, 1100)]
    alerts = [(150, 250), (300, 350), (500, 600), (1050, 1200)]
    hits, false, duplicates = _event_overlap(alerts, reference)
    assert hits == {0, 1, 2}
    assert false == 1
    assert duplicates == 1

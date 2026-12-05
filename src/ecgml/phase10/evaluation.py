"""Class-specific, detector-inclusive metrics and notification metrics."""

from dataclasses import dataclass

import numpy as np

from .alerts import LEGACY_AF, PVC_ALERT_PROB, PVC_GAP, Alerts
from .frontend import FS
from .models import beat_decisions
from .reference import RHYTHMS

BEAT_NAMES = ('Normal beat', 'PVC', 'Other beat', 'No reference beat')


def class_counts(matrix, index):
    tp = int(matrix[index, index])
    fn = int(matrix[index].sum() - tp)
    fp = int(matrix[:, index].sum() - tp)
    tn = int(matrix.sum()) - tp - fn - fp
    return {
        'support': tp + fn, 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
        'sensitivity': tp / (tp + fn) if tp + fn else None,
        'specificity': tn / (tn + fp) if tn + fp else None,
        'precision': tp / (tp + fp) if tp + fp else None,
        'f1': 2 * tp / (2 * tp + fp + fn) if tp + fn else None,
    }


def _matrix(ref, predicted, rows):
    predicted = np.where(predicted >= 0, predicted, 3)
    return np.bincount(ref * 4 + predicted, minlength=rows * 4).reshape(rows, 4)


@dataclass
class Scored:
    task: object
    beats: np.ndarray
    rhythms: np.ndarray
    pvc_prob: np.ndarray = None
    af_prob: np.ndarray = None
    pvc_alert_prob: float = PVC_ALERT_PROB['cnn']


def score(tasks, models, threshold, pvc_alert_prob=PVC_ALERT_PROB['cnn']):
    all_beats = np.full(len(tasks.beat_samples), -1, dtype=np.int8)
    pvc_prob = np.full(len(tasks.beat_samples), np.nan, dtype=np.float32)
    beat_scores = models['beat'].scores(tasks.beat_input)
    all_beats[tasks.beat_indices] = beat_decisions(beat_scores, threshold)
    pvc_prob[tasks.beat_indices] = beat_scores[:, 1]
    all_rhythms = np.full(len(tasks.rhythm_ends), -1, dtype=np.int8)
    af_prob = np.full(len(tasks.rhythm_ends), np.nan, dtype=np.float32)
    rhythm_scores = models['rhythm'].scores(tasks.rhythm_input)
    all_rhythms[tasks.rhythm_indices] = rhythm_scores.argmax(axis=1)
    af_prob[tasks.rhythm_indices] = rhythm_scores[:, 1]
    return Scored(tasks, all_beats, all_rhythms, pvc_prob, af_prob, pvc_alert_prob)


def confusion(scored):
    task = scored.task
    beat_predictions = np.full(len(task.reference_beats), -1, dtype=np.int8)
    matched = task.match_indices >= 0
    beat_predictions[task.match_indices[matched]] = scored.beats[matched]
    has_label = task.reference_beat_labels >= 0
    extra = scored.beats[~matched & (scored.beats >= 0)]
    beat = _matrix(np.r_[task.reference_beat_labels[has_label], np.full(len(extra), 3, dtype=np.int8)],
                   np.r_[beat_predictions[has_label], extra], 4)
    eligible_rhythm = task.rhythm_labels >= 0
    rhythm = _matrix(task.rhythm_labels[eligible_rhythm], scored.rhythms[eligible_rhythm], 3)
    return beat, rhythm


def _clusters(times):
    if len(times) == 0:
        return []
    return np.split(np.arange(len(times)), np.flatnonzero(np.diff(times) > PVC_GAP) + 1)


# AFib policies scored side by side. 'confirmed' is the policy of the first Phase 10 report.
AF_POLICIES = {
    'one_window': {'af_confirm': 1, 'af_clear': 1, 'af_prob': 0.0, 'af_hold': None},
    'confirmed': LEGACY_AF,
    'revised': {},
}


def _af_alerts(ends, predictions, probabilities, policy_args, length):
    """Alert intervals (start, end) in samples; an alert still active at the end of the record ends there."""
    policy = Alerts(**policy_args)
    intervals, start = [], None
    for end, code, probability in zip(ends, predictions, probabilities):
        change = policy.rhythm(RHYTHMS[code] if code >= 0 else None, probability, available=code >= 0)
        if change == 'start':
            start = int(end)
        elif change == 'end':
            intervals.append((start, int(end)))
    if policy.af_active:
        intervals.append((start, int(length)))
    return intervals


def _event_match(predicted, reference):
    hits, false, duplicates = {}, 0, 0
    starts = [start for start, _ in reference]
    for sample in predicted:
        index = np.searchsorted(starts, sample - 1, side='right') - 1
        if index < 0 or sample > reference[index][1]:
            false += 1
        elif index in hits:
            duplicates += 1
        else:
            hits[index] = sample
    return hits, false, duplicates


def _event_overlap(intervals, reference):
    """An episode is detected when an alert interval overlaps it; an alert overlapping none is false, and one
    overlapping only already-detected episodes is a duplicate."""
    hits, false, duplicates = set(), 0, 0
    for start, end in intervals:
        covered = {j for j, (a, b) in enumerate(reference) if start <= b and end >= a}
        if not covered:
            false += 1
        elif covered <= hits:
            duplicates += 1
        hits |= covered
    return hits, false, duplicates


def _overlap_samples(intervals, reference):
    return sum(max(0, min(b, d) - max(a, c)) for a, b in intervals for c, d in reference)


def notification_counts(scored):
    task, predicted = scored.task, scored.beats
    pvc = task.beat_samples[predicted == 1]
    refs = task.match_indices[predicted == 1]
    ref_pvc = np.flatnonzero(task.reference_beat_labels == 1)
    unknown = (refs >= 0) & np.isin(refs, np.flatnonzero(task.reference_beat_labels < 0))
    hit = np.isin(refs, ref_pvc)
    ref_groups = _clusters(task.reference_beats[ref_pvc])
    probability = (np.ones(len(pvc)) if scored.pvc_prob is None else scored.pvc_prob[predicted == 1])
    pvc_hits, gated_hits = set(), set()
    false_pvc_groups = gated_false = 0
    group_by_ref = {int(ref_pvc[i]): g for g, indices in enumerate(ref_groups) for i in indices}
    gate = Alerts(pvc_prob=scored.pvc_alert_prob)
    for group in _clusters(pvc):
        notified = any([gate.pvc(int(pvc[i]), float(probability[i])) for i in group])
        groups = {group_by_ref[int(refs[i])] for i in group if hit[i]}
        for found, active in ((pvc_hits, True), (gated_hits, notified)):
            if active and groups - found:
                found.add(min(groups - found))
        if not groups and (~unknown[group]).any():
            false_pvc_groups += 1
            gated_false += notified

    reference = task.reference
    ends = np.r_[reference.rhythm_start[1:], len(reference.mv)]
    af = list(zip(reference.rhythm_start[reference.rhythm_label == 1], ends[reference.rhythm_label == 1]))
    raw = task.reference.rhythm_windows(task.rhythm_ends - 1, task.rhythm_ends)
    long_af = {j for j, (a, b) in enumerate(af) if b - a >= 30 * FS}
    af_stats = {'reference_events': len(af), 'reference_events_at_least_30s': len(long_af),
                'reference_af_samples': int(sum(b - a for a, b in af)),
                'false_positive_windows': int(((raw >= 0) & (raw != 1) & (scored.rhythms == 1)).sum())}
    probabilities = (np.where(scored.rhythms == 1, 1.0, 0.0) if scored.af_prob is None else scored.af_prob)
    for label, policy in AF_POLICIES.items():
        intervals = _af_alerts(task.rhythm_ends, scored.rhythms, probabilities, policy, len(reference.mv))
        alarms = [start for start, _ in intervals]
        hits, false, duplicates = _event_match(alarms, af)
        covered, overlap_false, overlap_duplicates = _event_overlap(intervals, af)
        af_stats[label] = {
            'alerts': len(alarms), 'true_events': len(hits), 'false_alerts': false, 'duplicate_alerts': duplicates,
            'true_events_at_least_30s': sum(af[j][1] - af[j][0] >= 30 * FS for j in hits),
            'onset_delay_s': [(sample - af[j][0]) / FS for j, sample in hits.items()],
            'overlap_true_events': len(covered), 'overlap_true_events_at_least_30s': len(covered & long_af),
            'overlap_false_alerts': overlap_false, 'overlap_duplicate_alerts': overlap_duplicates,
            'alert_samples': int(sum(b - a for a, b in intervals)),
            'alert_samples_in_af': int(_overlap_samples(intervals, af)),
        }
    return {
        'pvc': {'reference_beats': len(ref_pvc), 'true_beats': int(hit.sum()),
                'false_beat_flags': int((~hit & ~unknown).sum()),
                'reference_clusters': len(ref_groups), 'true_clusters': len(pvc_hits), 'false_alerts': false_pvc_groups,
                'gated_true_clusters': len(gated_hits), 'gated_false_alerts': int(gated_false)},
        'afib': af_stats,
    }


def summarize(records):
    beat, rhythm = np.zeros((4, 4), dtype=np.int64), np.zeros((3, 4), dtype=np.int64)
    details = []
    hours = 0.0
    for scored in records:
        cur_beat, cur_rhythm = confusion(scored)
        beat += cur_beat
        rhythm += cur_rhythm
        task = scored.task
        hours += len(task.reference.mv) / FS / 3600
        details.append({'record': task.reference.name, 'hours': len(task.reference.mv) / FS / 3600,
                        'quality_unavailable_fraction': task.bad_fraction,
                        'rhythm_reference_transition_or_missing_windows': int((task.rhythm_labels < 0).sum()),
                        'PVC': class_counts(cur_beat, 1), 'NSR': class_counts(cur_rhythm, 0),
                        'AFib': class_counts(cur_rhythm, 1), 'events': notification_counts(scored)})
    result = {
        'hours': hours, 'records': len(details),
        'beat_confusion': {'reference': BEAT_NAMES, 'prediction': BEAT_NAMES[:3] + ('Unavailable',), 'counts': beat},
        'rhythm_confusion': {'reference': RHYTHMS, 'prediction': RHYTHMS + ('Unavailable',), 'counts': rhythm},
        'NSR': class_counts(rhythm, 0), 'PVC': class_counts(beat, 1), 'AFib': class_counts(rhythm, 1),
        'per_record': details,
    }
    for kind, names in (
        ('pvc', ('reference_beats', 'true_beats', 'false_beat_flags', 'reference_clusters', 'true_clusters', 'false_alerts',
                 'gated_true_clusters', 'gated_false_alerts')),
        ('afib', ('reference_events', 'reference_events_at_least_30s', 'reference_af_samples', 'false_positive_windows')),
    ):
        result[kind + '_events'] = {key: sum(r['events'][kind][key] for r in details) for key in names}
    pvc_events, af_events = result['pvc_events'], result['afib_events']
    pvc_events['false_beat_flags_per_hour'] = pvc_events['false_beat_flags'] / hours
    pvc_events['false_alerts_per_hour'] = pvc_events['false_alerts'] / hours
    pvc_events['gated_false_alerts_per_hour'] = pvc_events['gated_false_alerts'] / hours
    for policy in AF_POLICIES:
        rows = [r['events']['afib'][policy] for r in details]
        total = {key: sum(row[key] for row in rows) for key in
                 ('alerts', 'true_events', 'false_alerts', 'duplicate_alerts', 'true_events_at_least_30s',
                  'overlap_true_events', 'overlap_true_events_at_least_30s', 'overlap_false_alerts',
                  'overlap_duplicate_alerts', 'alert_samples', 'alert_samples_in_af')}
        delay = [delay for row in rows for delay in row['onset_delay_s']]
        total['median_onset_delay_s'] = float(np.median(delay)) if delay else None
        total['false_alerts_per_hour'] = total['false_alerts'] / hours
        total['overlap_false_alerts_per_hour'] = total['overlap_false_alerts'] / hours
        total['af_duration_sensitivity'] = total['alert_samples_in_af'] / max(1, af_events['reference_af_samples'])
        total['af_duration_precision'] = (total['alert_samples_in_af'] / total['alert_samples']
                                          if total['alert_samples'] else None)
        af_events[policy] = total
    return result

"""Class-specific, detector-inclusive metrics and notification metrics."""

from dataclasses import dataclass

import numpy as np

from .alerts import AF_CLEAR, AF_CONFIRM, PVC_GAP, Alerts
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


def score(tasks, models, threshold):
    all_beats = np.full(len(tasks.beat_samples), -1, dtype=np.int8)
    all_beats[tasks.beat_indices] = beat_decisions(models['beat'].scores(tasks.beat_input), threshold)
    all_rhythms = np.full(len(tasks.rhythm_ends), -1, dtype=np.int8)
    all_rhythms[tasks.rhythm_indices] = models['rhythm'].scores(tasks.rhythm_input).argmax(axis=1)
    return Scored(tasks, all_beats, all_rhythms)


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


def _af_alerts(ends, predictions, confirm, clear):
    policy = Alerts(af_confirm=confirm, af_clear=clear)
    starts = []
    for end, code in zip(ends, predictions):
        change = policy.rhythm(RHYTHMS[code] if code >= 0 else None)
        if change == 'start':
            starts.append(end)
    return starts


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


def notification_counts(scored):
    task, predicted = scored.task, scored.beats
    pvc = task.beat_samples[predicted == 1]
    refs = task.match_indices[predicted == 1]
    ref_pvc = np.flatnonzero(task.reference_beat_labels == 1)
    unknown = (refs >= 0) & np.isin(refs, np.flatnonzero(task.reference_beat_labels < 0))
    hit = np.isin(refs, ref_pvc)
    ref_groups = _clusters(task.reference_beats[ref_pvc])
    pvc_hits = set()
    false_pvc_groups = 0
    group_by_ref = {int(ref_pvc[i]): g for g, indices in enumerate(ref_groups) for i in indices}
    for group in _clusters(pvc):
        groups = {group_by_ref[int(refs[i])] for i in group if hit[i]}
        if groups - pvc_hits:
            pvc_hits.add(min(groups - pvc_hits))
        elif not groups and (~unknown[group]).any():
            false_pvc_groups += 1

    reference = task.reference
    ends = np.r_[reference.rhythm_start[1:], len(reference.mv)]
    af = list(zip(reference.rhythm_start[reference.rhythm_label == 1], ends[reference.rhythm_label == 1]))
    raw = task.reference.rhythm_windows(task.rhythm_ends - 1, task.rhythm_ends)
    af_stats = {'reference_events': len(af), 'reference_events_at_least_30s': sum(b-a >= 30*FS for a,b in af),
                'false_positive_windows': int(((raw >= 0) & (raw != 1) & (scored.rhythms == 1)).sum())}
    for confirm, clear, label in ((1, 1, 'one_window'), (AF_CONFIRM, AF_CLEAR, 'confirmed')):
        alarms = _af_alerts(task.rhythm_ends, scored.rhythms, confirm, clear)
        hits, false, duplicates = _event_match(alarms, af)
        af_stats[label] = {
            'alerts': len(alarms), 'true_events': len(hits), 'false_alerts': false, 'duplicate_alerts': duplicates,
            'true_events_at_least_30s': sum(af[j][1] - af[j][0] >= 30 * FS for j in hits),
            'onset_delay_s': [(sample - af[j][0]) / FS for j, sample in hits.items()],
        }
    return {
        'pvc': {'reference_beats': len(ref_pvc), 'true_beats': int(hit.sum()),
                'false_beat_flags': int((~hit & ~unknown).sum()),
                'reference_clusters': len(ref_groups), 'true_clusters': len(pvc_hits), 'false_alerts': false_pvc_groups},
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
        details.append({'record': task.reference.name, 'quality_unavailable_fraction': task.bad_fraction,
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
        ('pvc', ('reference_beats', 'true_beats', 'false_beat_flags', 'reference_clusters', 'true_clusters', 'false_alerts')),
        ('afib', ('reference_events', 'reference_events_at_least_30s', 'false_positive_windows')),
    ):
        result[kind + '_events'] = {key: sum(r['events'][kind][key] for r in details) for key in names}
    pvc_events, af_events = result['pvc_events'], result['afib_events']
    pvc_events['false_beat_flags_per_hour'] = pvc_events['false_beat_flags'] / hours
    pvc_events['false_alerts_per_hour'] = pvc_events['false_alerts'] / hours
    for policy in ('one_window', 'confirmed'):
        rows = [r['events']['afib'][policy] for r in details]
        total = {key: sum(row[key] for row in rows) for key in
                 ('alerts', 'true_events', 'false_alerts', 'duplicate_alerts', 'true_events_at_least_30s')}
        delay = [delay for row in rows for delay in row['onset_delay_s']]
        total['median_onset_delay_s'] = float(np.median(delay)) if delay else None
        total['false_alerts_per_hour'] = total['false_alerts'] / hours
        af_events[policy] = total
    return result

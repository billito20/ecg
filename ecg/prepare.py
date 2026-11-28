import json
from collections import Counter
import numpy as np
import wfdb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .core import ROOT, CFG, CLASSES, GROUPS, MAPPING, NON_BEATS, patient_id, save_json, CausalFilter, windows, rr_features

def main():
    audit = json.loads((ROOT/'artifacts/data_audit.json').read_text())
    eligible, excluded = [], {}
    for item in audit:
        record = item['record']
        if record in CFG['excluded_paced']:
            excluded[record] = 'Paced record excluded from entire experiment'
        elif CFG['lead'] not in item['leads']:
            excluded[record] = 'No MLII lead; no substitute lead allowed'
        else:
            eligible.append(record)
    # Randomize patient IDs, not beats; no stratification or label-driven search.
    patients = sorted(set(patient_id(r) for r in eligible))
    order = np.random.default_rng(CFG['seed']).permutation(patients).tolist()
    ntest, nval = round(len(order)*.2), round(len(order)*.2)
    ids = {'test': order[:ntest], 'validation': order[ntest:ntest+nval], 'train': order[ntest+nval:]}
    partitions = {split: [r for r in eligible if patient_id(r) in group] for split, group in ids.items()}
    assert not (set(ids['train']) & set(ids['validation']) or set(ids['test']) & set(ids['train']) or set(ids['validation']) & set(ids['test']))
    manifest = {'seed': CFG['seed'], 'patient_groups': ids, 'records': partitions,
                'record_to_patient': {r: patient_id(r) for r in eligible}, 'exclusions': excluded,
                'policy': 'Patient permutation before waveform segmentation; 60/20/20 rounded patient counts; labels not used to choose split.',
                'subject_source': 'https://physionet.org/files/mitdb/1.0.0/mitdbdir/records.htm#202'}
    save_json(ROOT/'artifacts/split_manifest.json', manifest)
    save_json(ROOT/'artifacts/label_mapping.json', {'classes': CLASSES, 'groups': GROUPS, 'explicit_non_beats': NON_BEATS,
        'unmapped_policy': 'Any symbol absent from groups is excluded and counted; never silently assigned to Q.',
        'source': 'de Chazal et al., IEEE TBME 51(7), 2004, Table I. DOI 10.1109/TBME.2004.827359',
        'scope': 'MIT-BIH beat symbols; not a claim of complete EC57 conformance.'})
    (ROOT/'data/processed').mkdir(parents=True, exist_ok=True)
    (ROOT/'artifacts/plots').mkdir(parents=True, exist_ok=True)
    summary = {}
    for split, records in partitions.items():
        xs, ys, rrs, recs, positions = [], [], [], [], []
        skipped_symbols, boundary = Counter(), 0
        for record in records:
            w = wfdb.rdrecord(str(ROOT/'data/raw'/record))
            a = wfdb.rdann(str(ROOT/'data/raw'/record), 'atr')
            raw = w.p_signal[:, w.sig_name.index(CFG['lead'])]
            assert w.units[w.sig_name.index(CFG['lead'])] == 'mV'
            filtered = CausalFilter().process(raw)
            selected = np.array([s in MAPPING for s in a.symbol])
            skipped_symbols.update(s for s in a.symbol if s not in MAPPING)
            peaks = a.sample[selected]
            y = np.array([MAPPING[s] for s in a.symbol if s in MAPPING], dtype=np.int64)
            x, valid = windows(filtered, peaks)
            rr = rr_features(peaks)[valid]
            boundary += int((~valid).sum())
            xs.append(x); ys.append(y[valid]); rrs.append(rr)
            recs.extend([record]*len(x)); positions.extend(peaks[valid])
            if record == records[0]:
                lo, hi = 3600, 7200
                fig, axes = plt.subplots(2, 1, figsize=(13, 5), sharex=True)
                axes[0].plot(np.arange(lo,hi)/360, raw[lo:hi], lw=.7)
                axes[0].set_title(f'MIT-BIH {record} MLII: raw ECG (mV)')
                axes[1].plot(np.arange(lo,hi)/360, filtered[lo:hi], lw=.7)
                p = peaks[(peaks>=lo)&(peaks<hi)]
                axes[1].scatter(p/360, filtered[p], s=18, c='red', label='Reference beat locations')
                axes[1].set_title('Causal 0.5-40 Hz filtered ECG (mV)'); axes[1].legend(); axes[1].set_xlabel('Time (s)')
                fig.tight_layout(); fig.savefig(ROOT/f'artifacts/plots/{split}_waveform.png', dpi=140); plt.close(fig)
        y = np.concatenate(ys)
        np.savez_compressed(ROOT/f'data/processed/{split}.npz', x=np.concatenate(xs), y=y, rr=np.concatenate(rrs),
                            record=np.array(recs), peak=np.array(positions))
        summary[split] = {'records': len(records), 'patients': len(ids[split]), 'beats': len(y),
                          'support': dict(zip(CLASSES, np.bincount(y,minlength=5).tolist())),
                          'class_records': {c:len(set(np.array(recs)[y==i])) for i,c in enumerate(CLASSES)},
                          'class_patients': {c:len(set(patient_id(r) for r in np.array(recs)[y==i])) for i,c in enumerate(CLASSES)},
                          'excluded_annotations': dict(skipped_symbols), 'boundary_or_warmup_excluded': boundary}
        print(split, summary[split], flush=True)
    save_json(ROOT/'artifacts/class_support.json', summary)
    save_json(ROOT/'artifacts/preprocessing.json', {'config': CFG, 'filter': 'scipy.signal.butter SOS, zero initial state, sosfilt causal',
        'units': 'mV', 'lead': 'MLII only', 'normalization': 'Per-window mean/std (floor 1e-5), clip [-6,6]; no population fit',
        'window': '[-250 ms, +350 ms), 216 samples at 360Hz', 'rr': 'previous RR and previous RR / mean of preceding up to 8 RR intervals; fixed 1s startup prior',
        'boundary': 'drop incomplete windows and peaks before 2s filter warmup',
        'annotation_use': 'class target and reference beat positions only; no symbol/rhythm labels input to either model'})

if __name__ == '__main__':
    main()

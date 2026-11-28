"""Held-out evaluation after validation-only selection; no training here."""
import json
import numpy as np
import wfdb
from .core import ROOT, CFG, CLASSES, MAPPING, save_json, CausalFilter, windows, rr_features, detected_peaks
from .models import Predictor
from .metrics import save_metrics, measure

def match_peaks(reference, detected, tolerance):
    """Chronological one-to-one nearest available reference matching."""
    matches, used = [], set()
    for j, peak in enumerate(detected):
        lo = np.searchsorted(reference, peak-tolerance)
        hi = np.searchsorted(reference, peak+tolerance,side='right')
        options = [i for i in range(lo,hi) if i not in used]
        if options:
            i = min(options,key=lambda i: abs(reference[i]-peak))
            used.add(i); matches.append((i,j))
    return matches

def replay_record(record, predictor=None):
    predictor = predictor or Predictor()
    w = wfdb.rdrecord(str(ROOT/'data/raw'/str(record)))
    if 'MLII' not in w.sig_name or w.fs != CFG['fs']:
        raise ValueError('Requires MLII ECG at 360Hz')
    raw = w.p_signal[:,w.sig_name.index('MLII')]
    filtered = CausalFilter().process(raw)
    events = detected_peaks(filtered)
    x, valid = windows(filtered,events[:,0])
    rr = rr_features(events[:,0])[valid]
    peaks = events[valid,0]
    available = np.maximum(events[valid,1], peaks+CFG['post_samples']-1)
    return {'raw':raw,'filtered':filtered,'peaks':peaks,'available':available,
            'scores':predictor.scores(x,rr),'rr':rr}

def main():
    predictor = Predictor()
    test = np.load(ROOT/'data/processed/test.npz')
    scores = predictor.scores(test['x'],test['rr'])
    reference_metrics = save_metrics('selected_test_reference',test['y'],scores.argmax(1))
    per_record = {}
    for record in np.unique(test['record']):
        mask = test['record']==record
        per_record[record] = measure(test['y'][mask],scores[mask].argmax(1))
    save_json(ROOT/'artifacts/metrics/test_per_record.json',per_record)
    manifest = json.loads((ROOT/'artifacts/split_manifest.json').read_text())
    totals = {'reference_beats':0,'detected_peaks':0,'matched':0}
    cm = np.zeros((6,6),dtype=np.int64)
    detail,errors, matched_truth,matched_pred = {},[],[],[]
    for record in manifest['records']['test']:
        result = replay_record(record,predictor)
        a = wfdb.rdann(str(ROOT/'data/raw'/record),'atr')
        selected = np.array([s in MAPPING for s in a.symbol])
        rp = a.sample[selected]
        ry = np.array([MAPPING[s] for s in a.symbol if s in MAPPING])
        valid = (rp>=CFG['warmup_samples']) & (rp+CFG['post_samples']<=650000)
        rp,ry = rp[valid],ry[valid]
        dp, pred = result['peaks'],result['scores'].argmax(1)
        matches = match_peaks(rp,dp,CFG['peak_tolerance_samples'])
        ri,dj = set(),set()
        for i,j in matches:
            cm[ry[i],pred[j]]+=1; ri.add(i); dj.add(j)
            errors.append(int(dp[j]-rp[i])); matched_truth.append(int(ry[i])); matched_pred.append(int(pred[j]))
        for i in set(range(len(rp)))-ri:
            cm[ry[i],5]+=1
        for j in set(range(len(dp)))-dj:
            cm[5,pred[j]]+=1
        entry={'reference_beats':len(rp),'detected_peaks':len(dp),'matched':len(matches)}
        detail[record]=entry
        for key in totals:
            totals[key]+=entry[key]
    precision=totals['matched']/max(totals['detected_peaks'],1)
    recall=totals['matched']/max(totals['reference_beats'],1)
    detection = {**totals,'precision':precision,'recall':recall,'f1':2*precision*recall/max(precision+recall,1e-12),
                 'tolerance_ms':CFG['peak_tolerance_samples']/360*1000,
                 'median_abs_timing_error_ms':float(np.median(np.abs(errors))/360*1000) if errors else None,
                 'per_record':detail,'protocol':'Mapped beat symbols; 2s warmup and incomplete right windows excluded; one-to-one +/-150ms matching; non-beat annotations ignored.'}
    save_json(ROOT/'artifacts/metrics/peak_detection_test.json',detection)
    by_class = {}
    for i,name in enumerate(CLASSES):
        p=cm[i,i]/max(cm[:,i].sum(),1); r=cm[i,i]/max(cm[i,:].sum(),1)
        by_class[name]={'precision':float(p),'recall':float(r),'f1':float(2*p*r/max(p+r,1e-12)),'support':int(cm[i,:].sum())}
    end_to_end = {'classes_and_missing':CLASSES+['missing_or_spurious'], 'confusion_matrix':cm.tolist(),
                 'normalized_confusion_matrix':(cm/np.maximum(cm.sum(1,keepdims=True),1)).tolist(),
                 'per_class':by_class,'macro_f1':float(np.mean([v['f1'] for v in by_class.values()])),
                 'balanced_accuracy_all_five':float(np.mean([v['recall'] for v in by_class.values()])),
                 'correct_classified_fraction_of_reference_beats':float(np.trace(cm[:5,:5])/max(totals['reference_beats'],1)),
                 'note':'Missed beats count as FN; spurious peaks as FP. Scores have not been calibrated. Timing tolerance is permissive.'}
    save_json(ROOT/'artifacts/metrics/end_to_end_test.json',end_to_end)
    save_metrics('test_detected_matched_only',np.array(matched_truth),np.array(matched_pred))
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(13,5))
    for ax,key in zip(axs,['confusion_matrix','normalized_confusion_matrix']):
        mat=np.array(end_to_end[key]); ax.imshow(mat,cmap='Blues')
        for i in range(6):
            for j in range(6):
                ax.text(j,i,f'{mat[i,j]:.2f}' if key.startswith('normalized') else str(mat[i,j]),ha='center',va='center',fontsize=8,
                        color='white' if mat[i,j]>mat.max()/2 else 'black')
        ax.set_xticks(range(6),CLASSES+['Missed'],rotation=35); ax.set_yticks(range(6),CLASSES+['Spurious'])
        ax.set_xlabel('Predicted'); ax.set_ylabel('Reference'); ax.set_title(key)
    fig.tight_layout();fig.savefig(ROOT/'artifacts/plots/end_to_end_confusion.png',dpi=140);plt.close(fig)
    print('Reference classification:',reference_metrics['macro_f1'],'Peak F1:',detection['f1'],'End-to-end macro F1:',end_to_end['macro_f1'])

if __name__ == '__main__':
    main()

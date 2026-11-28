"""Generate a readable report exclusively from measured artifacts."""
import json
from .core import ROOT, CLASSES

def read(name):
    return json.loads((ROOT/'artifacts'/name).read_text())

def main():
    support=read('class_support.json'); selection=read('selection.json')
    baseline=read('metrics/baseline_validation.json'); cnn=read('metrics/cnn_validation.json')
    test=read('metrics/selected_test_reference.json'); peak=read('metrics/peak_detection_test.json')
    end=read('metrics/end_to_end_test.json'); export=read('export_assessment.json')
    manifest=read('split_manifest.json'); training=read('cnn_training.json')
    lines=['# Measured experiment results','',
        'These results come from original MIT-BIH v1.0.0 ECG, not synthetic data. This is a single fixed patient-disjoint academic experiment, not clinical validation.','',
        '## Split and support','', '| Partition | Patients | Records | Beats | N | S | V | F | Q |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for split,v in support.items():
        lines.append(f'| {split} | {v["patients"]} | {v["records"]} | {v["beats"]} | '+ ' | '.join(str(v['support'][c]) for c in CLASSES)+' |')
    lines.extend(['','Records 201 and 202 share one patient ID. The split is created before beat extraction; patient sets are asserted disjoint. No test information selects the model.','',
                  'Excluded records: '+ '; '.join(f'{r}: {why}' for r,why in manifest['exclusions'].items())+'.','',
                  '## Validation-only model selection','',
                  '| Model | Macro F1 (five classes) | Balanced accuracy | Accuracy |',
                  '|---|---:|---:|---:|'])
    for name,m in [('ExtraTrees baseline',baseline),('Compact 1D CNN',cnn)]:
        lines.append(f'| {name} | {m["macro_f1"]:.4f} | {m["balanced_accuracy"]:.4f} | {m["accuracy"]:.4f} |')
    lines.extend(['',f'Selected model: **{selection["selected"]}**, using validation macro F1 only. CNN ran {training["epochs_run"]} epochs; best checkpoint epoch {training["best_epoch"]}. CPU training; {training["parameters"]:,} CNN parameters.','',
                  '## A. Held-out classification at reference locations','',
                  f'Macro F1: **{test["macro_f1"]:.4f}**. Balanced accuracy: **{test["balanced_accuracy"]:.4f}**. Accuracy: **{test["accuracy"]:.4f}**.','',
                  'This experiment assumes expert beat locations and is not end-to-end performance.','',
                  '| Class | Support | Precision | Recall | F1 |','|---|---:|---:|---:|---:|'])
    for c in CLASSES:
        m=test['per_class'][c]
        lines.append(f'| {c} | {int(m["support"])} | {m["precision"]:.4f} | {m["recall"]:.4f} | {m["f1-score"]:.4f} |')
    lines.extend(['','Held-out representation by class:','', '| Class | Records with class | Patients with class |', '|---|---:|---:|'])
    for c in CLASSES:
        lines.append(f'| {c} | {support["test"]["class_records"][c]} | {support["test"]["class_patients"][c]} |')
    import numpy as np
    matrix=np.asarray(test['confusion_matrix'])
    mistakes=sorted([(int(matrix[i,j]),CLASSES[i],CLASSES[j]) for i in range(5) for j in range(5) if i!=j],reverse=True)
    lines.extend(['','Largest reference-location classification confusions (true → predicted): '+ '; '.join(f'{a} → {b}: {n:,}' for n,a,b in mistakes[:4] if n)+'.'])
    lines.extend(['', f'Generalization is weak: S recall is {test["per_class"]["S"]["recall"]:.2%}; V recall is {test["per_class"]["V"]["recall"]:.2%}, but V precision is only {test["per_class"]["V"]["precision"]:.2%}. Neither F nor Q has established detection performance. The validation score did not transfer reliably to unseen test patients.'])
    lines.extend(['','![Reference classification confusion matrices](artifacts/plots/selected_test_reference_confusion.png)','',
        '## B. Detected peaks and end-to-end classification','',
        f'Peak detector: {peak["matched"]:,} matches / {peak["reference_beats"]:,} reference beats and {peak["detected_peaks"]:,} detections. Precision **{peak["precision"]:.4f}**, recall **{peak["recall"]:.4f}**, F1 **{peak["f1"]:.4f}** using a permissive ±{peak["tolerance_ms"]:.0f} ms tolerance. Median absolute matched timing error: {peak["median_abs_timing_error_ms"]} ms.','',
        f'The detector missed {peak["reference_beats"]-peak["matched"]:,} reference beats and added {peak["detected_peaks"]-peak["matched"]:,} spurious peaks. These false detections can distort BPM and cause extra class alerts.','',
        f'Full end-to-end macro F1: **{end["macro_f1"]:.4f}**. Balanced recall over all five classes: **{end["balanced_accuracy_all_five"]:.4f}**. Correct class and detected beat as a fraction of reference beats: **{end["correct_classified_fraction_of_reference_beats"]:.4f}**. Missed beats contribute FN; spurious peaks contribute FP.','',
        '| Class | Reference support | Precision | Recall | F1 |','|---|---:|---:|---:|---:|'])
    for c,m in end['per_class'].items():
        lines.append(f'| {c} | {m["support"]} | {m["precision"]:.4f} | {m["recall"]:.4f} | {m["f1"]:.4f} |')
    lines.extend(['','![End-to-end confusion matrices](artifacts/plots/end_to_end_confusion.png)','',
        'Matched-detections-only classification is saved separately in `artifacts/metrics/test_detected_matched_only.json`; it omits detector misses and is not the full pipeline result.','',
        '## Interpretation and limitations','',
        '- The majority N class can dominate accuracy. Macro F1 and per-class recall expose minority errors; N also includes bundle-branch and escape beats. It does not mean a healthy patient.',
        '- The Q group after paced-record exclusions has very few examples. The five-class task is implemented, but Q performance is not established. Zero-support classes receive zero F1; absent-class recall is undefined in substance even when shown as zero.',
        '- Test classes below 30 beats: '+ ', '.join(test['insufficient_classes_under_30_beats'])+'. The threshold is a descriptive flag, not a statistical guarantee.',
        '- Some minority labels are concentrated in only a few patients. One patient-disjoint split does not establish stable generalization or confidence intervals; no independent-beat confidence claim is made.',
        '- The simple causal detector has fixed heuristics and can confuse T waves, noise or wide/low-amplitude QRS complexes. Its detected centers differ from reference centers, changing morphology windows and past-RR features.',
        '- The 250 ms refractory interval limits detection of closely spaced beats. The permissive matching tolerance can overstate timing usefulness; inspect per-record peak results and timing errors.',
        '- No model score calibration or clinical alarm validation was performed. The rate-rule thresholds in the demo are illustrative and independent of ML.',
        '- The dataset contains historical Holter ECG with different lead configurations and noise from future AD8232 hardware. No hardware or PPG transfer claim is supported.',
        '- There is no atrial-fibrillation detector, diagnostic rhythm classifier, noise/lead-off model or prospective clinical validation.','',
        '## Portability and cost','',
        f'CNN checkpoint: {export["cnn_checkpoint_bytes"]:,} bytes. Baseline checkpoint: {export["baseline_checkpoint_bytes"]:,} bytes. Selected-model CPU batch-one median {export["cpu_batch1_median_ms"]:.3f} ms, p95 {export["cpu_batch1_p95_ms"]:.3f} ms on this i7-12700H; preprocessing/detection excluded.','',
        f'ONNX export status: **{export["export_status"]}**.'])
    if export['export_status']=='verified':
        lines.append(f'Compared {export["validation_samples_compared"]} validation windows; maximum logit error {export["max_abs_logit_error"]:.8g}, argmax agreement {export["argmax_agreement"]:.4f}. ONNX size {export["onnx_bytes"]:,} bytes.')
    else:
        lines.append('Actual failure: `'+export['error']+'`.')
    lines.extend(['','The exported artifact is the CNN candidate. If the baseline was selected, the ONNX CNN is not the selected final model. ONNX parity is desktop portability, not ESP32-S3 compatibility. MCU operator support, activation/scratch RAM, quantization, firmware, on-device latency and AD8232 validation remain unfinished. See `HARDWARE.md`.','',
        '## Saved evidence','',
        'Raw and row-normalized matrices, per-class reports, patient/record counts, peak results, per-record test metrics, learning history, model selection, provenance, and preprocessing metadata are saved in `artifacts/`. Exact setup and commands are in `README.md`; execution history and failures are in `PROGRESS.md`.'])
    (ROOT/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    history=read('training_history.json')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    axes[0].plot([v['epoch'] for v in history],[v['train_loss'] for v in history],marker='.')
    axes[0].set(xlabel='Epoch',ylabel='Weighted training cross entropy',title='CNN training loss')
    axes[1].plot([v['epoch'] for v in history],[v['validation_macro_f1'] for v in history],marker='.')
    axes[1].set(xlabel='Epoch',ylabel='Macro F1 (five classes)',title='CNN validation selection')
    fig.tight_layout();fig.savefig(ROOT/'artifacts/plots/training_curves.png',dpi=140);plt.close(fig)
    print('Wrote RESULTS.md from real artifacts.')

if __name__=='__main__':
    main()

"""Desktop ONNX portability check; does not establish ESP32-S3 compatibility."""
import json
import time
import numpy as np
import torch
from .core import ROOT, CFG, save_json
from .models import BeatCNN, Predictor

def main():
    torch.set_num_threads(CFG['threads'])
    va=np.load(ROOT/'data/processed/validation.npz')
    model=BeatCNN()
    model.load_state_dict(torch.load(ROOT/'artifacts/cnn.pt',map_location='cpu',weights_only=True));model.eval()
    x=torch.from_numpy(va['x'][:128,None]);rr=torch.from_numpy(va['rr'][:128])
    report={'scope':'Desktop CNN candidate ONNX export; not an ESP32 firmware build or an MCU compatibility claim',
            'selected_model':json.loads((ROOT/'artifacts/selection.json').read_text())['selected'],
            'cnn_parameters':sum(p.numel() for p in model.parameters()),
            'cnn_checkpoint_bytes':(ROOT/'artifacts/cnn.pt').stat().st_size,
            'baseline_checkpoint_bytes':(ROOT/'artifacts/baseline.joblib').stat().st_size,
            'hardware_tested':False,'quantization':'Not attempted; representative hardware/quantization validation pending'}
    try:
        import onnxruntime as ort
        path=ROOT/'artifacts/cnn.onnx'
        torch.onnx.export(model,(x[:1],rr[:1]),str(path),input_names=['ecg','rr'],output_names=['logits'],
                          dynamic_axes={'ecg':{0:'batch'},'rr':{0:'batch'},'logits':{0:'batch'}},opset_version=17,dynamo=False)
        opts=ort.SessionOptions();opts.intra_op_num_threads=CFG['threads']
        session=ort.InferenceSession(str(path),sess_options=opts,providers=['CPUExecutionProvider'])
        exported=session.run(None,{'ecg':x.numpy(),'rr':rr.numpy()})[0]
        with torch.inference_mode():
            original=model(x,rr).numpy()
        np.testing.assert_allclose(exported,original,atol=1e-4,rtol=1e-4)
        report.update(export_status='verified',onnx_bytes=path.stat().st_size,
            validation_samples_compared=len(x),max_abs_logit_error=float(np.max(np.abs(exported-original))),
            argmax_agreement=float(np.mean(exported.argmax(1)==original.argmax(1))))
    except Exception as exc:
        report.update(export_status='failed',error=f'{type(exc).__name__}: {exc}')
        print('ONNX export failed:',report['error'],flush=True)
    predictor=Predictor()
    # Warmup and measured batch-1 model inference, preprocessing and detector excluded.
    for _ in range(10):
        predictor.scores(va['x'][:1],va['rr'][:1])
    timings=[]
    for _ in range(100):
        t=time.perf_counter();predictor.scores(va['x'][:1],va['rr'][:1]);timings.append((time.perf_counter()-t)*1000)
    report.update(cpu_batch1_median_ms=float(np.median(timings)),cpu_batch1_p95_ms=float(np.percentile(timings,95)),
                  measured_on='Windows i7-12700H CPU; includes Predictor wrapper; excludes acquisition/filtering/detection',
                  embedded_next_steps=['Select MCU runtime and supported operators','Measure activation/scratch RAM in MCU toolchain',
                      'Quantize with training-only representative data; compare desktop predictions',
                      'Flash and benchmark on ESP32-S3','Collect and independently validate AD8232 ECG'])
    save_json(ROOT/'artifacts/export_assessment.json',report)
    print(report,flush=True)

if __name__=='__main__':
    main()

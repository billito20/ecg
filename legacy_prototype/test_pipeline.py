import json
import numpy as np
import pytest
from ecg.core import ROOT, CFG, MAPPING, GROUPS, patient_id, CausalFilter, normalize, windows, rr_features, PeakDetector, detected_peaks
from ecg.serial_adapter import validate_packet

def test_mapping():
    assert GROUPS=={'N':['N','L','R','e','j'],'S':['A','a','J','S'],'V':['V','E'],'F':['F'],'Q':['/','f','Q']}
    assert len(MAPPING)==15
    assert all(s not in MAPPING for s in ['+','~','|','!','[',']','x','^'])

def test_patient_separation():
    assert patient_id('201')==patient_id('202')
    manifest=json.loads((ROOT/'artifacts/split_manifest.json').read_text())
    groups={k:{patient_id(r) for r in v} for k,v in manifest['records'].items()}
    assert groups['train'].isdisjoint(groups['test'])
    assert groups['train'].isdisjoint(groups['validation'])
    assert groups['test'].isdisjoint(groups['validation'])
    assert len(set.union(*groups.values()))==sum(map(len,groups.values()))
    for split in groups:
        data=np.load(ROOT/f'data/processed/{split}.npz')
        assert set(data['record'])==set(manifest['records'][split])

def test_real_signal_chunk_consistency():
    import wfdb
    w=wfdb.rdrecord(str(ROOT/'data/raw/100'),sampto=7200)
    raw=w.p_signal[:,w.sig_name.index('MLII')]
    whole=CausalFilter().process(raw)
    f=CausalFilter();chunked=np.concatenate([f.process(raw[i:i+137]) for i in range(0,len(raw),137)])
    np.testing.assert_allclose(whole,chunked,atol=1e-12)
    np.testing.assert_array_equal(detected_peaks(whole,37),detected_peaks(whole,360))
    # Prefix results never depend on later samples.
    prefix=detected_peaks(whole[:3600])
    full=detected_peaks(whole)
    np.testing.assert_array_equal(prefix,full[full[:,1]<3600])

def test_segmentation_normalization_and_past_rr():
    import wfdb
    w=wfdb.rdrecord(str(ROOT/'data/raw/100'),sampto=7200)
    filtered=CausalFilter().process(w.p_signal[:,0])
    x,mask=windows(filtered,np.array([10,1000,7199]))
    assert mask.tolist()==[False,True,False]
    assert x.shape==(1,216)
    np.testing.assert_allclose(x,normalize(filtered[910:1126][None]),atol=1e-6)
    p=np.array([100,450,800,900])
    np.testing.assert_array_equal(rr_features(p)[:3],rr_features(p[:3]))

@pytest.mark.parametrize('kind',['baseline','cnn'])
def test_saved_model_reload(kind):
    from ecg.models import Predictor
    data=np.load(ROOT/'data/processed/validation.npz')
    p=Predictor(kind);q=Predictor(kind)
    a=p.scores(data['x'][:10],data['rr'][:10]);b=q.scores(data['x'][:10],data['rr'][:10])
    assert a.shape==(10,5) and np.isfinite(a).all()
    np.testing.assert_allclose(a,b,atol=1e-7)
    np.testing.assert_allclose(a.sum(1),1,atol=1e-6)
    with pytest.raises(ValueError,match='ECG'):
        p.scores(data['x'][:1],data['rr'][:1],signal_type='PPG')
    with pytest.raises(ValueError):
        p.scores(np.full((1,216),np.nan),data['rr'][:1])

def test_serial_contract():
    packet={'timestamp_s':1.,'sample_value':.2,'sampling_rate_hz':360,'signal_type':'ECG','units':'mV','lead':'MLII'}
    assert validate_packet(packet)['sample_value']==.2
    for field,value in [('signal_type','PPG'),('units','ADC'),('sampling_rate_hz',250),('timestamp_s',float('nan'))]:
        with pytest.raises(ValueError):
            validate_packet({**packet,field:value})
    with pytest.raises(ValueError,match='timestamp'):
        validate_packet(packet,previous_timestamp=1.)

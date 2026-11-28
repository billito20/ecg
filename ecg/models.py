import json
import joblib
import numpy as np
import torch
from torch import nn
from .core import ROOT, CFG, features

class BeatCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(1, 12, 7, padding=3), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(12, 24, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(24, 32, 5, padding=2), nn.ReLU(), nn.AdaptiveAvgPool1d(6), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(32*6+2, 48), nn.ReLU(), nn.Dropout(.15), nn.Linear(48, 5))

    def forward(self, x, rr):
        return self.head(torch.cat([self.conv(x), rr], dim=1))

def cnn_scores(model, x, rr):
    scores = []
    model.eval()
    with torch.inference_mode():
        for i in range(0, len(x), 512):
            logits = model(torch.from_numpy(x[i:i+512,None].astype(np.float32)), torch.from_numpy(rr[i:i+512].astype(np.float32)))
            scores.append(torch.softmax(logits, dim=1).numpy())
    return np.concatenate(scores) if scores else np.empty((0,5), dtype=np.float32)

class Predictor:
    def __init__(self, kind=None):
        torch.set_num_threads(CFG['threads'])
        selection=json.loads((ROOT/'artifacts/selection.json').read_text())
        if selection['config']!=CFG:
            raise ValueError('Configuration differs from saved training protocol; restore config or retrain')
        self.kind = kind or selection['selected']
        if self.kind == 'baseline':
            self.model = joblib.load(ROOT/'artifacts/baseline.joblib')
        elif self.kind == 'cnn':
            self.model = BeatCNN()
            self.model.load_state_dict(torch.load(ROOT/'artifacts/cnn.pt',map_location='cpu',weights_only=True))
            self.model.eval()
        else:
            raise ValueError(f'Unknown model {self.kind}')

    def scores(self, x, rr, signal_type='ECG'):
        if signal_type != 'ECG':
            raise ValueError('Only ECG is supported; PPG requires separate training and validation.')
        x,rr = np.asarray(x,dtype=np.float32),np.asarray(rr,dtype=np.float32)
        if x.ndim!=2 or x.shape[1]!=216 or rr.shape!=(len(x),2) or not np.isfinite(x).all() or not np.isfinite(rr).all():
            raise ValueError('Invalid normalized ECG windows or RR input')
        if not len(x):
            return np.empty((0,5),dtype=np.float32)
        if self.kind=='cnn':
            return cnn_scores(self.model,x,rr)
        out = np.zeros((len(x),5),dtype=np.float32)
        out[:,self.model.classes_] = self.model.predict_proba(features(x,rr))
        return out

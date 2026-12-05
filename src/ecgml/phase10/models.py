"""Train and benchmark an RBF-kernel SVM approximation and a compact 1D CNN."""

from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter_ns

import joblib
import numpy as np
from scipy.special import softmax
from sklearn.kernel_approximation import Nystroem
from sklearn.metrics import f1_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits
import torch
from torch import nn

from ..cnn import BeatCNN
from ..common import load_json, sha256
from .features import Inputs, svm_inputs

SEED = 42
FAMILIES = ('svm', 'cnn')
TASKS = ('beat', 'rhythm')
CNN_CHANNELS = (12, 20)
CNN_KERNELS = (7, 5)
CNN_HIDDEN = 24
CNN_POOL = 5


def _cnn(spec):
    return BeatCNN(
        n_side=spec['side'], n_classes=3, channels=CNN_CHANNELS, kernel_sizes=CNN_KERNELS,
        dropout=0.15, hidden=CNN_HIDDEN, use_side_features=True, pooled_length=CNN_POOL,
        in_channels=spec['channels'],
    )


@dataclass
class SVM:
    """Nyström features with the normalizer folded into the fitted linear SVM margins."""

    task: str
    mean: np.ndarray
    scale: np.ndarray
    centers: np.ndarray
    weights: np.ndarray
    bias: np.ndarray
    gamma: float
    use_db4: bool = True

    def scores(self, inputs):
        if not len(inputs.side):
            return np.empty((0, 3), np.float32)
        values = svm_inputs(inputs, self.task) if self.use_db4 else inputs.side
        scaled = (values - self.mean) / self.scale
        squared = np.sum(scaled ** 2, axis=1)[:, None] + np.sum(self.centers ** 2, axis=1)
        squared -= 2 * (scaled @ self.centers.T)
        kernel = np.exp(-self.gamma * np.maximum(squared, 0))
        return softmax(kernel @ self.weights + self.bias, axis=1)


def fit_svm(task, train, labels, use_db4=True):
    values = svm_inputs(train, task) if use_db4 else train.side
    scaler = StandardScaler().fit(values)
    scaled = scaler.transform(values)
    gamma = 1 / scaled.shape[1]
    # A fixed-size RBF basis caps storage and compute per embedded prediction.
    # Uniform class quotas for the landmarks keep rare morphology in the basis.
    rng = np.random.default_rng(SEED)
    basis = np.concatenate([rng.choice(np.flatnonzero(labels == code),
                                       min(64, int((labels == code).sum())), replace=False)
                            for code in range(3)])
    kernel = Nystroem(gamma=gamma, n_components=len(basis), random_state=SEED).fit(scaled[basis])
    transformed = kernel.transform(scaled)
    classifier = LinearSVC(C=0.3, class_weight='balanced', max_iter=6000, random_state=SEED)
    classifier.fit(transformed, labels)
    return SVM(task, scaler.mean_.astype(np.float32), scaler.scale_.astype(np.float32),
               kernel.components_.astype(np.float32),
               (kernel.normalization_.T @ classifier.coef_.T).astype(np.float32),
               classifier.intercept_.astype(np.float32), gamma, use_db4)


class CNN:
    def __init__(self, net, mean, scale, spec, device):
        self.net = net.eval()
        self.mean = torch.as_tensor(mean, device=device)
        self.scale = torch.as_tensor(scale, device=device)
        self.spec = spec
        self.device = device

    def scores(self, inputs):
        result = []
        with torch.inference_mode():
            for start in range(0, len(inputs.side), 512):
                part = inputs.take(slice(start, start + 512))
                series = torch.as_tensor(part.series, device=self.device)
                side = torch.as_tensor(part.side, device=self.device)
                logits = self.net(series, (side - self.mean) / self.scale)
                result.append(logits.softmax(1).cpu().numpy())
        return np.concatenate(result) if result else np.empty((0, 3), np.float32)

    def save(self, path):
        torch.save({'state': self.net.cpu().state_dict(), 'mean': self.mean.cpu(),
                    'scale': self.scale.cpu(), 'spec': self.spec}, path)
        self.net.to(self.device)

    @classmethod
    def load(cls, path, device='cpu'):
        saved = torch.load(path, map_location=device, weights_only=True)
        net = _cnn(saved['spec']).to(device)
        net.load_state_dict(saved['state'])
        return cls(net, saved['mean'], saved['scale'], saved['spec'], device)


def fit_cnn(train, labels, validation, validation_labels, device, epochs):
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    spec = {'side': train.side.shape[1], 'channels': train.series.shape[1], 'length': train.series.shape[2]}
    net = _cnn(spec).to(device)
    mean = train.side.mean(axis=0)
    scale = np.maximum(train.side.std(axis=0), 1e-5)
    predictor = CNN(net, mean, scale, spec, device)
    x = torch.from_numpy(train.series)
    side = torch.from_numpy((train.side - mean) / scale)
    y = torch.from_numpy(labels.astype(np.int64))
    weights = 1 / np.sqrt(np.bincount(labels, minlength=3))
    weighted_loss = nn.CrossEntropyLoss(weight=torch.tensor(weights / weights.mean(), dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.001)
    best_state, best_score, best_epoch = None, -1.0, 0
    history = []
    order = torch.Generator().manual_seed(SEED)
    for epoch in range(epochs):
        net.train()
        total = 0.0
        for batch in torch.randperm(len(y), generator=order).split(512):
            optimizer.zero_grad(set_to_none=True)
            loss = weighted_loss(net(x[batch].to(device), side[batch].to(device)), y[batch].to(device))
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        net.eval()
        scores = predictor.scores(validation)
        if spec['channels'] == 2:
            threshold = pvc_threshold(validation_labels, scores)
            predicted = beat_decisions(scores, threshold)
            score = float(f1_score(validation_labels == 1, predicted == 1, zero_division=0))
        else:
            score = float(f1_score(validation_labels, scores.argmax(1), labels=[0, 1, 2],
                                   average='macro', zero_division=0))
        metric = 'validation_pvc_f1' if spec['channels'] == 2 else 'validation_macro_f1'
        history.append({'epoch': epoch + 1, 'train_loss': total / len(y), metric: score})
        print(f'  epoch {epoch + 1}: loss {total / len(y):.4f}, validation F1 {score:.4f}', flush=True)
        if score > best_score + 1e-5:
            best_state, best_score, best_epoch = deepcopy(net.state_dict()), score, epoch + 1
        elif epoch + 1 - best_epoch >= 5:
            break
    net.load_state_dict(best_state)
    return predictor, history


def pvc_threshold(labels, scores):
    precision, recall, thresholds = precision_recall_curve(labels == 1, scores[:, 1])
    f1 = (2 * precision * recall / np.maximum(precision + recall, 1e-9))[:-1]
    return float(thresholds[f1.argmax()])


def beat_decisions(scores, threshold):
    return np.where(scores[:, 1] >= threshold, 1, np.where(scores[:, 0] >= scores[:, 2], 0, 2))


def load_model(directory, family, task, device='cpu'):
    if family == 'svm':
        return joblib.load(directory / f'{task}_svm.joblib')
    return CNN.load(directory / f'{task}_cnn.pt', device)


def load_release(directory, family=None, device='cpu'):
    manifest = load_json(directory / 'selection.json')
    family = family or manifest['selected']
    for artifact in manifest['families'][family]['tasks'].values():
        if sha256(directory / artifact['filename']) != artifact['sha256']:
            raise ValueError(f'Model release checksum mismatch: {artifact["filename"]}')
    models = {task: load_model(directory, family, task, device) for task in TASKS}
    return models, manifest['families'][family]['pvc_threshold']


def benchmark(model, inputs, path):
    times = []
    with threadpool_limits(1):
        for i in range(120):
            row = inputs.take(slice(i % len(inputs.side), i % len(inputs.side) + 1))
            t0 = perf_counter_ns()
            model.scores(row)
            if i >= 20:
                times.append((perf_counter_ns() - t0) / 1e6)
    result = {'file_bytes': path.stat().st_size, 'cpu_batch1_p50_ms': float(np.median(times)),
              'cpu_batch1_p95_ms': float(np.quantile(times, 0.95))}
    if isinstance(model, SVM):
        result.update({'model_float32_bytes': sum(x.nbytes for x in (
            model.mean, model.scale, model.centers, model.weights, model.bias)),
            'rbf_evaluations': len(model.centers),
            'rbf_squared_distance_terms': model.centers.size, 'linear_mac': model.weights.size})
    else:
        length, channels = model.spec['length'], model.spec['channels']
        mac = 0
        for k, features in zip(CNN_KERNELS, CNN_CHANNELS):
            mac += length * channels * features * k
            length //= 2
            channels = features
        mac += (channels * CNN_POOL + model.spec['side']) * CNN_HIDDEN + CNN_HIDDEN * 3
        result.update({'model_float32_bytes': sum(p.numel() * 4 for p in model.net.parameters()),
                       'approximate_mac': mac})
    return result

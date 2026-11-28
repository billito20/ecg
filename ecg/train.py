import argparse
import copy
import random
import time
import joblib
import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier
from torch.utils.data import TensorDataset, DataLoader
from .core import ROOT, CFG, save_json, features
from .models import BeatCNN, cnn_scores
from .metrics import measure, save_metrics

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['baseline','cnn','all'], default='all')
    args = parser.parse_args()
    random.seed(CFG['seed']); np.random.seed(CFG['seed']); torch.manual_seed(CFG['seed'])
    torch.set_num_threads(CFG['threads']); torch.use_deterministic_algorithms(True)
    tr = np.load(ROOT/'data/processed/train.npz'); va = np.load(ROOT/'data/processed/validation.npz')
    started = time.perf_counter()
    if args.model in ('baseline','all'):
        model = ExtraTreesClassifier(n_estimators=160,max_depth=22,min_samples_leaf=2,
                                     class_weight='balanced',n_jobs=CFG['threads'],random_state=CFG['seed'])
        model.fit(features(tr['x'],tr['rr']),tr['y'])
        joblib.dump(model,ROOT/'artifacts/baseline.joblib',compress=3)
        metrics = save_metrics('baseline_validation',va['y'],model.predict(features(va['x'],va['rr'])))
        print(f'Baseline validation macro F1={metrics["macro_f1"]:.4f}; elapsed {time.perf_counter()-started:.1f}s',flush=True)
    if args.model in ('cnn','all'):
        model = BeatCNN()
        optimizer = torch.optim.Adam(model.parameters(),lr=CFG['learning_rate'])
        count = np.bincount(tr['y'],minlength=5)
        weights = np.sqrt(len(tr['y'])/np.maximum(count,1))
        weights[count==0] = 0
        loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights/weights[weights>0].mean(),dtype=torch.float32))
        loader = DataLoader(TensorDataset(torch.from_numpy(tr['x'][:,None]),torch.from_numpy(tr['rr']),torch.from_numpy(tr['y'])),
                            batch_size=CFG['batch_size'],shuffle=True,num_workers=0,
                            generator=torch.Generator().manual_seed(CFG['seed']))
        best, stale, history, state = -1., 0, [], None
        for epoch in range(CFG['epochs']):
            tick = time.perf_counter(); model.train(); total=0.
            for x,rr,y in loader:
                optimizer.zero_grad(); loss=loss_fn(model(x,rr),y); loss.backward(); optimizer.step(); total+=loss.item()*len(y)
            score = measure(va['y'],cnn_scores(model,va['x'],va['rr']).argmax(1))['macro_f1']
            history.append({'epoch':epoch+1,'train_loss':total/len(tr['y']),'validation_macro_f1':score,'seconds':time.perf_counter()-tick})
            print(history[-1],flush=True)
            if score>best:
                best,stale,state = score,0,copy.deepcopy(model.state_dict())
                torch.save(state,ROOT/'artifacts/cnn.pt')
            else:
                stale+=1
            save_json(ROOT/'artifacts/training_history.json',history)
            if stale>=CFG['patience']:
                break
        model.load_state_dict(state)
        save_metrics('cnn_validation',va['y'],cnn_scores(model,va['x'],va['rr']).argmax(1))
        save_json(ROOT/'artifacts/cnn_training.json',{'device':'cpu','cuda_available':torch.cuda.is_available(),
            'parameters':sum(p.numel() for p in model.parameters()),'class_counts_train':count.tolist(),
            'loss_class_weights':weights.tolist(),'best_epoch':max(history,key=lambda h:h['validation_macro_f1'])['epoch'],
            'seed':CFG['seed'],'epochs_run':len(history)})
    paths = [ROOT/f'artifacts/metrics/{kind}_validation.json' for kind in ['baseline','cnn']]
    if all(path.exists() for path in paths):
        scores = {kind:__import__('json').loads(path.read_text())['macro_f1'] for kind,path in zip(['baseline','cnn'],paths)}
        selected = max(scores,key=scores.get)
        save_json(ROOT/'artifacts/selection.json',{'selected':selected,'validation_macro_f1':scores,'criterion':CFG['selection_metric'],
            'test_used_for_selection':False,'tie_break':'baseline by insertion order','config':CFG})
        print(f'Selected {selected}: {scores}',flush=True)

if __name__ == '__main__':
    main()

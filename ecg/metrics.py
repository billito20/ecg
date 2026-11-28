import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, recall_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .core import ROOT, CLASSES, save_json

def measure(y, predicted):
    cm = confusion_matrix(y, predicted, labels=np.arange(5))
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    present = np.unique(y)
    return {'per_class': classification_report(y,predicted,labels=np.arange(5), target_names=CLASSES,output_dict=True,zero_division=0),
        'macro_f1': float(f1_score(y,predicted,labels=np.arange(5),average='macro',zero_division=0)),
        'balanced_accuracy': float(recall_score(y,predicted,labels=present,average='macro',zero_division=0)),
        'accuracy': float(accuracy_score(y,predicted)), 'confusion_matrix': cm.tolist(), 'normalized_confusion_matrix': norm.tolist(),
        'macro_policy': 'Macro F1 over all five predefined classes, including zero-support classes as zero; balanced accuracy over true-present classes',
        'insufficient_classes_under_30_beats': [CLASSES[i] for i in range(5) if (y==i).sum()<30]}

def save_metrics(name, y, predicted):
    metrics = measure(y,predicted)
    save_json(ROOT/f'artifacts/metrics/{name}.json', metrics)
    fig, axes = plt.subplots(1,2,figsize=(11,4.5))
    for ax, key, title in zip(axes,['confusion_matrix','normalized_confusion_matrix'],['Raw counts','Row-normalized']):
        mat = np.array(metrics[key]); ax.imshow(mat,cmap='Blues')
        for i in range(5):
            for j in range(5):
                ax.text(j,i,f'{mat[i,j]:.2f}' if 'normalized' in key else str(mat[i,j]),ha='center',va='center',fontsize=8,
                        color='white' if mat[i,j] > mat.max()/2 else 'black')
        ax.set_xticks(range(5),CLASSES); ax.set_yticks(range(5),CLASSES)
        ax.set_xlabel('Predicted'); ax.set_ylabel('Reference'); ax.set_title(title)
    fig.suptitle(name); fig.tight_layout(); fig.savefig(ROOT/f'artifacts/plots/{name}_confusion.png',dpi=140); plt.close(fig)
    return metrics

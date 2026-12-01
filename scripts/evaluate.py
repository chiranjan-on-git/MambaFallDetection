import argparse, json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from falldet.evaluation import evaluate_model
from falldet.utils import load_yaml, save_json

def main():
    p=argparse.ArgumentParser(description='Evaluate trained models on untouched test participants.')
    p.add_argument('--config',default='configs/evaluation.yaml'); a=p.parse_args(); c=load_yaml(a.config); out=Path(c.get('results_dir','results')); results=[]; cms={}
    for name in ('cnn_lstm','mamba_inspired'):
        m,cm=evaluate_model(name,c.get('data_dir','data/processed'),c.get('checkpoint_dir','models/checkpoints'),c.get('results_dir','results'),c.get('benchmark_warmup',20),c.get('benchmark_repeats',200)); results.append(m); cms[name]=cm
    pd.DataFrame([{'model':m['model_name'],'accuracy':m['accuracy'],'macro_f1':m['macro_f1'],'weighted_f1':m['weighted_f1'],'fall_recall':m['fall_sensitivity'],'false_positive_rate':m['false_positive_rate'],'parameters':m['total_parameters'],'checkpoint_size_mb':m['checkpoint_size_mb'],'median_latency_ms':m['benchmark']['latency_ms_median'],'p95_latency_ms':m['benchmark']['latency_ms_p95']} for m in results]).to_csv(out/'metrics/model_comparison.csv',index=False)
    for name,cm in cms.items():
        fig,ax=plt.subplots(figsize=(5,4)); im=ax.imshow(cm); ax.set_xticks([0,1],['non_fall','fall']); ax.set_yticks([0,1],['non_fall','fall']); ax.set_xlabel('Predicted'); ax.set_ylabel('Actual'); ax.set_title(f'{name}: test confusion matrix')
        for (i,j),v in np.ndenumerate(cm): ax.text(j,i,str(v),ha='center',va='center')
        fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(out/f'plots/confusion_matrix_{name}.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for name in ('cnn_lstm','mamba_inspired'):
        path=out/'logs'/f'{name}_training.json'
        if path.exists():
            h=__import__('json').load(open(path))['history']; ax.plot([x['epoch'] for x in h],[x['train_loss'] for x in h],label=f'{name} train'); ax.plot([x['epoch'] for x in h],[x['val_loss'] for x in h],linestyle='--',label=f'{name} validation')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Cross-entropy loss'); ax.set_title('Training histories'); ax.legend(); fig.tight_layout(); fig.savefig(out/'plots/training_curves.png',dpi=150); plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(9,4)); names=[m['model_name'] for m in results]
    axs[0].bar(names,[m['macro_f1'] for m in results]); axs[0].set_title('Test macro F1'); axs[0].set_ylim(0,1)
    axs[1].bar(names,[m['benchmark']['latency_ms_median'] for m in results]); axs[1].set_title('Median CPU latency (ms/window)')
    fig.tight_layout(); fig.savefig(out/'plots/model_comparison.png',dpi=150); plt.close(fig)
    print(json.dumps({'evaluated_models':names,'comparison_csv':str(out/'metrics/model_comparison.csv')},indent=2))
if __name__=='__main__': main()

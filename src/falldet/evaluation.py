from __future__ import annotations
import time, platform, sys
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score, confusion_matrix, classification_report, roc_auc_score, average_precision_score
from .dataset import load_splits, WindowDataset
from .models import build_model
from .utils import save_json

def load_checkpoint(path, device='cpu'):
    ck=torch.load(path,map_location=device,weights_only=False); model=build_model(ck['config']); model.load_state_dict(ck['model_state_dict']); model.eval(); return model,ck

def evaluate_model(model_name, data_dir='data/processed', checkpoint_dir='models/checkpoints', results_dir='results', benchmark_warmup=20, benchmark_repeats=200):
    data=load_splits(data_dir); X,y=data['test']; ckpath=Path(checkpoint_dir)/f'{model_name}_best.pt'
    if not ckpath.exists(): raise FileNotFoundError(f"Checkpoint not found: {ckpath}. Train the model first.")
    model,ck=load_checkpoint(ckpath); xt=torch.tensor(X,dtype=torch.float32); preds=[]; probs=[]
    with torch.no_grad():
        for start in range(0,len(xt),128):
            logits=model(xt[start:start+128]); probs.extend(torch.softmax(logits,dim=1)[:,1].tolist()); preds.extend(logits.argmax(1).tolist())
    p=np.asarray(preds); prob=np.asarray(probs); pr,rc,f1,sup=precision_recall_fscore_support(y,p,labels=[0,1],zero_division=0)
    cm=confusion_matrix(y,p,labels=[0,1]); tn,fp,fn,tp=cm.ravel()
    metrics={'model_name':model_name,'test_windows':len(y),'accuracy':float(accuracy_score(y,p)),'per_class':{'non_fall':{'precision':float(pr[0]),'recall':float(rc[0]),'f1':float(f1[0]),'support':int(sup[0])},'fall':{'precision':float(pr[1]),'recall':float(rc[1]),'f1':float(f1[1]),'support':int(sup[1])}},'macro_f1':float(f1_score(y,p,average='macro',zero_division=0)),'weighted_f1':float(f1_score(y,p,average='weighted',zero_division=0)),'fall_sensitivity':float(rc[1]),'false_positive_rate':float(fp/(fp+tn)) if fp+tn else None,'confusion_matrix':cm.tolist(),'confusion_matrix_labels':['non_fall','fall'],'classification_report':classification_report(y,p,labels=[0,1],target_names=['non_fall','fall'],zero_division=0,output_dict=True),'roc_auc':float(roc_auc_score(y,prob)) if len(np.unique(y))==2 else None,'pr_auc_average_precision':float(average_precision_score(y,prob)) if len(np.unique(y))==2 else None,'checkpoint':str(ckpath),'checkpoint_size_mb':ckpath.stat().st_size/1e6,'total_parameters':sum(x.numel() for x in model.parameters()),'trainable_parameters':sum(x.numel() for x in model.parameters() if x.requires_grad)}
    if len(X):
        sample=xt[:1]
        with torch.no_grad():
            for _ in range(max(0,int(benchmark_warmup))): model(sample)
            times=[]
            for _ in range(max(1,int(benchmark_repeats))):
                start=time.perf_counter_ns(); model(sample); times.append((time.perf_counter_ns()-start)/1e6)
        metrics['benchmark']={'device':'CPU','batch_size':1,'warmup_runs':int(benchmark_warmup),'timed_repetitions':max(1,int(benchmark_repeats)),'latency_ms_median':float(np.percentile(times,50)),'latency_ms_p90':float(np.percentile(times,90)),'latency_ms_p95':float(np.percentile(times,95)),'latency_ms_p99':float(np.percentile(times,99)),'window_duration_seconds':float(ck['config'].get('window_seconds',2.0)),'environment':{'platform':platform.platform(),'python':sys.version,'torch':torch.__version__}}
    out=Path(results_dir); (out/'metrics').mkdir(parents=True,exist_ok=True); (out/'plots').mkdir(parents=True,exist_ok=True)
    save_json(metrics,out/'metrics'/f'{model_name}_metrics.json')
    return metrics,cm

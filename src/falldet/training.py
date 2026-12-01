from __future__ import annotations
import json, time, platform, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score
from .dataset import WindowDataset, load_splits
from .models import build_model
from .utils import seed_everything, save_json

def train(config, smoke_test=False):
    seed_everything(int(config.get('seed',42))); device=torch.device('cpu')
    data=load_splits(config['data_dir']); Xtr,ytr=data['train']; Xv,yv=data['val']
    for name, y in [('train',ytr),('validation',yv)]:
        if len(np.unique(y))<2: raise ValueError(f"{name} split must contain both classes for meaningful training/selection; found {np.unique(y).tolist()}. Adjust subject split/data coverage.")
    model=build_model(config).to(device); batch=int(config.get('batch_size',64)); epochs=min(int(config.get('epochs',30)),2) if smoke_test else int(config.get('epochs',30))
    train_loader=DataLoader(WindowDataset(Xtr,ytr),batch_size=batch,shuffle=True); val_loader=DataLoader(WindowDataset(Xv,yv),batch_size=batch,shuffle=False)
    counts=np.bincount(ytr,minlength=2); weights=len(ytr)/(2*np.maximum(counts,1)); criterion=nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32))
    optimizer=torch.optim.AdamW(model.parameters(),lr=float(config.get('learning_rate',1e-3)),weight_decay=float(config.get('weight_decay',1e-4)))
    out=Path(config.get('results_dir','results')); (out/'logs').mkdir(parents=True,exist_ok=True); ckdir=Path(config.get('checkpoint_dir','models/checkpoints')); ckdir.mkdir(parents=True,exist_ok=True)
    name=config['model_name']; best=float('inf'); patience=int(config.get('patience',6)); stale=0; history=[]; started=time.time()
    for epoch in range(epochs):
        model.train(); losses=[]
        for xb,yb in train_loader:
            optimizer.zero_grad(set_to_none=True); logits=model(xb); loss=criterion(logits,yb); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),5.0); optimizer.step(); losses.append(float(loss.detach()))
        model.eval(); vloss=[]; preds=[]; truths=[]
        with torch.no_grad():
            for xb,yb in val_loader:
                logits=model(xb); vloss.append(float(criterion(logits,yb))); preds.extend(logits.argmax(1).tolist()); truths.extend(yb.tolist())
        row={'epoch':epoch+1,'train_loss':float(np.mean(losses)),'val_loss':float(np.mean(vloss)),'val_accuracy':float(accuracy_score(truths,preds)),'val_macro_f1':float(f1_score(truths,preds,average='macro',zero_division=0))}; history.append(row)
        print(f"[{name}] epoch {epoch+1}/{epochs} train_loss={row['train_loss']:.4f} val_loss={row['val_loss']:.4f} val_macro_f1={row['val_macro_f1']:.4f}")
        if row['val_loss'] < best:
            best=row['val_loss']; stale=0
            torch.save({'model_name':name,'model_state_dict':model.state_dict(),'config':dict(config),'epoch':epoch+1,'val_loss':best,'history':history},ckdir/f'{name}_best.pt')
            save_json(dict(config),ckdir/f'{name}_config.json')
        else:
            stale+=1
            if stale>=patience and not smoke_test: break
    save_json({'model_name':name,'history':history,'elapsed_seconds':time.time()-started,'smoke_test':smoke_test,'environment':{'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,'device':'cpu'}},out/'logs'/f'{name}_training.json')
    with (out/'logs'/f'{name}_history.csv').open('w') as f:
        f.write('epoch,train_loss,val_loss,val_accuracy,val_macro_f1\n')
        for r in history: f.write(','.join(str(r[k]) for k in ('epoch','train_loss','val_loss','val_accuracy','val_macro_f1'))+'\n')
    return {'checkpoint':str(ckdir/f'{name}_best.pt'),'epochs_completed':len(history),'best_val_loss':best}

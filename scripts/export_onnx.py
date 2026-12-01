"""Optional ONNX export; not part of the required core pipeline."""
import argparse
from pathlib import Path
import torch
from falldet.evaluation import load_checkpoint

def main():
 p=argparse.ArgumentParser(); p.add_argument('--model',choices=['cnn_lstm','mamba_inspired'],required=True); p.add_argument('--output-dir',default='models/onnx'); a=p.parse_args()
 try: import onnx  # noqa
 except ImportError as e: raise SystemExit('Optional dependency missing. Install with: pip install -e ".[onnx]"') from e
 path=Path('models/checkpoints')/f'{a.model}_best.pt'; model,ck=load_checkpoint(path); shape=ck.get('config',{}); timesteps=int(round(shape.get('window_seconds',2)*200)); sample=torch.zeros(1,timesteps,shape.get('channels',6)); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
 torch.onnx.export(model,sample,out/f'{a.model}.onnx',input_names=['sensor_window'],output_names=['logits'],dynamic_axes={'sensor_window':{0:'batch'},'logits':{0:'batch'}},opset_version=17)
 print(f'Exported {out/f"{a.model}.onnx"}; numerical equivalence/runtime still need separate validation before claiming optimization.')
if __name__=='__main__': main()

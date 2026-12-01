import argparse, json
from falldet.evaluation import evaluate_model

def main():
 p=argparse.ArgumentParser(description='Benchmark CPU latency and checkpoint footprint.'); p.add_argument('--model',choices=['cnn_lstm','mamba_inspired'],required=True); p.add_argument('--warmup',type=int,default=20); p.add_argument('--repeats',type=int,default=200); a=p.parse_args(); metrics,_=evaluate_model(a.model,benchmark_warmup=a.warmup,benchmark_repeats=a.repeats); print(json.dumps(metrics['benchmark'],indent=2))
if __name__=='__main__': main()

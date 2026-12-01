import argparse, json
from falldet.training import train
from falldet.utils import load_yaml

def main():
    p=argparse.ArgumentParser(description='Train one configured fall-detection model.')
    p.add_argument('--config',required=True); p.add_argument('--smoke-test',action='store_true',help='Run at most 2 epochs for pipeline verification, not research results.')
    a=p.parse_args(); print(json.dumps(train(load_yaml(a.config),smoke_test=a.smoke_test),indent=2))
if __name__=='__main__': main()

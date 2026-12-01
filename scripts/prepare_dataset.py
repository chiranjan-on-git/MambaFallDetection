import argparse, json
from falldet.preprocessing import prepare_dataset
from falldet.utils import load_yaml

def main():
    p=argparse.ArgumentParser(description='Prepare SisFall windows and leakage-resistant subject splits.')
    p.add_argument('--config',default='configs/data.yaml'); a=p.parse_args(); result=prepare_dataset(load_yaml(a.config)); print(json.dumps(result,indent=2))
if __name__=='__main__': main()

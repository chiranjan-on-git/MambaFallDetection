import argparse, json
from pathlib import Path
from falldet.sisfall import inspect_dataset
from falldet.utils import save_json

def main():
    p=argparse.ArgumentParser(description='Inspect extracted SisFall recordings without guessing channel semantics.')
    p.add_argument('--data-root',default='data/raw/SisFall'); p.add_argument('--output',default='results/logs/dataset_inspection.json')
    a=p.parse_args(); report=inspect_dataset(a.data_root); print(json.dumps(report,indent=2)); save_json(report,a.output)
if __name__=='__main__': main()

import numpy as np
from falldet.sisfall import discover_files, read_recording, inspect_dataset
from falldet.preprocessing import make_windows

def test_parser_and_discovery(sisfall_fixture):
    files=discover_files(sisfall_fixture); assert len(files)==12
    arr,info=read_recording(files[0]['path']); assert arr.shape==(500,9); assert info['rows']==500
    report=inspect_dataset(sisfall_fixture); assert report['subject_count']==6; assert report['valid_sample_rows']==6000

def test_windows_do_not_cross_recording():
    signal=np.zeros((900,6)); xs,meta=make_windows(signal,1,'SA01','one.txt',400,200)
    assert len(xs)==3; assert all(m['recording']=='one.txt' for m in meta); assert meta[-1]['end_sample']==800

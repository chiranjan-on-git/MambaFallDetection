import json
import yaml
from falldet.preprocessing import prepare_dataset

def test_subject_split_and_train_only_scaler(sisfall_fixture,tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg={'seed':42,'data_root':str(sisfall_fixture),'output_dir':'data/processed','sample_rate_hz':200,'window_seconds':2,'overlap':.5,'channel_indices':[0,1,2,6,7,8],'acc_scale':1/256,'gyro_scale':1/16,'train_fraction':.7,'val_fraction':.15,'test_fraction':.15}
    result=prepare_dataset(cfg); assert result['windows']>0
    m=json.load(open('data/processed/split_manifest.json')); s=m['subject_splits']
    assert not(set(s['train'])&set(s['val'])); assert not(set(s['train'])&set(s['test'])); assert not(set(s['val'])&set(s['test']))
    assert set(m['normalization_fit_subjects'])==set(s['train'])

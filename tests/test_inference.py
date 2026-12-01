import pandas as pd
import pytest
from falldet.inference import validate_sensor_frame,CHANNELS

def test_csv_validation():
    df=pd.DataFrame({c:[0.0]*400 for c in CHANNELS})
    assert validate_sensor_frame(df,200).shape==(400,6)
    with pytest.raises(ValueError,match='Sampling rate mismatch'): validate_sensor_frame(df,100)
    with pytest.raises(ValueError,match='canonical units'): validate_sensor_frame(df,200,acc_unit='raw counts')
    with pytest.raises(ValueError,match='missing'): validate_sensor_frame(df.drop(columns=['gyro_z']),200)

def test_predict_window_with_saved_artifacts(tmp_path):
    import json
    import numpy as np
    import torch
    from falldet.models import CNNLSTMClassifier
    from falldet.inference import predict_window
    scaler=tmp_path/'scaler.json'
    scaler.write_text(json.dumps({'mean':[0]*6,'std':[1]*6,'channels':CHANNELS}))
    cfg={'model_name':'cnn_lstm','channels':6,'conv_channels':[8,12],'kernel_size':5,'lstm_hidden_size':8,'lstm_layers':1,'dropout':0.0,'window_seconds':2.0}
    model=CNNLSTMClassifier(channels=6,conv_channels=(8,12),kernel_size=5,lstm_hidden_size=8,dropout=0.0)
    checkpoint=tmp_path/'cnn_lstm_best.pt'
    torch.save({'model_name':'cnn_lstm','model_state_dict':model.state_dict(),'config':cfg},checkpoint)
    result=predict_window(np.zeros((400,6),dtype=np.float32),'cnn_lstm',str(checkpoint),str(scaler),200)
    assert result['predicted_class'] in ('fall','non_fall')
    assert abs(sum(result['class_probabilities'].values())-1)<1e-5
    assert result['inference_latency_ms']>=0

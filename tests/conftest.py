from pathlib import Path
import numpy as np
import pytest

@pytest.fixture
def sisfall_fixture(tmp_path):
    root=tmp_path/'SisFall'; root.mkdir()
    rng=np.random.default_rng(123)
    for s in range(1,7):
        subject=f'SA{s:02d}'
        for trial,fall in [('D01',False),('F01',True)]:
            # 500 samples, 9 raw columns; fall signal has larger amplitude but is synthetic test data only.
            x=rng.normal(0,40 if not fall else 150,size=(500,9)).astype(int)
            np.savetxt(root/f'{trial}_{subject}_R01.txt',x,fmt='%d',delimiter=',')
    return root

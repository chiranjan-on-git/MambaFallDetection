import torch
import pytest
from falldet.models import CNNLSTMClassifier,MambaInspiredClassifier

@pytest.mark.parametrize('model',[CNNLSTMClassifier(),MambaInspiredClassifier()])
def test_forward_backward_and_save_load(model,tmp_path):
    x=torch.randn(2,400,6); y=torch.tensor([0,1]); out=model(x)
    assert out.shape==(2,2) and torch.isfinite(out).all()
    loss=torch.nn.functional.cross_entropy(out,y); loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
    path=tmp_path/'model.pt'; torch.save(model.state_dict(),path); model2=type(model)(); model2.load_state_dict(torch.load(path,weights_only=True)); model.eval(); model2.eval()
    with torch.no_grad(): assert torch.allclose(model(x),model2(x),atol=1e-6)

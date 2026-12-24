import random
from pathlib import Path

import pytest
import torch
from torch import nn

from src.data.quality_policy import observed_quality, ModalityDropout
from src.models.classifier import vmax_to_category
from src.models.fusion import ReliabilityGate, LocalGlobalPooling
from src.models.multimodal import CycloneModel
from src.models.ordinal import THRESHOLDS, CATEGORY_NAMES, CoralHead, ordinal_targets, decode_ordinal, category_probabilities
from src.models.multitask_loss import MultiTaskLoss
from src.training.checkpoint import save_checkpoint, restore_checkpoint
from src.training.experiment import load_experiment, read_artifacts, build_components, smoke_rows
from src.training.train_phase3 import train_or_evaluate_batch, run_epoch


@pytest.fixture(autouse=True,scope="module")
def threads():
    previous=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def test_fresh_shared_backbone_and_stem():
    torch.manual_seed(42);e0=CycloneModel(3)
    torch.manual_seed(42);e1=CycloneModel(4,use_masks=True)
    torch.manual_seed(42);e2=CycloneModel(4,use_masks=True,gated=True,local_global=True,ordinal=True)
    first=e0.features[0][0].weight
    for model in (e1,e2):
        stem=model.features[0][0].weight
        assert stem.shape[1]==8
        assert torch.equal(stem[:,:3],first)
        torch.testing.assert_close(stem[:,3:4],first.mean(1,keepdim=True))
        assert stem[:,4:].eq(0).all()
        assert torch.equal(model.features[1][0].block[0][0].weight,e0.features[1][0].block[0][0].weight)


@pytest.mark.parametrize("channels,masks,gated,local,ordinal,dim",[(3,False,False,False,False,1280),(4,True,False,False,False,1280),(4,True,True,True,True,1344)])
def test_model_shapes(channels,masks,gated,local,ordinal,dim):
    model=CycloneModel(channels,masks,gated,local,ordinal).eval()
    x=torch.randn(2,channels,201,201);mask=torch.ones_like(x,dtype=torch.uint8);mask[0,-1]=0;mask[1]=0
    with torch.inference_mode():out=model(x,mask)
    assert out["vmax"].shape==(2,) and out["embedding"].shape==(2,dim)
    assert out["eligible"].tolist()==[True,False] and torch.isfinite(out["vmax"]).all() and (out["vmax"]>=0).all()
    assert out["gating_weights"][0,-1]==0 and out["gating_weights"][1].eq(0).all()
    if ordinal:
        assert out["ordinal_logits"].shape==(2,7) and out["intermediate_shape"]==(13,13)
    else:assert out["ordinal_logits"] is None
    prediction=model.predict(x,mask)
    assert prediction[0]["status"]=="ok" and prediction[1]["status"]=="insufficient_data"
    assert prediction[1]["vmax_knots"] is None and prediction[1]["provisional_category"] is None


def test_optional_mask_and_input_validation():
    model=CycloneModel(3).eval()
    x=torch.randn(1,3,64,64)
    with torch.inference_mode(): assert model(x)["eligible"].item()
    with pytest.raises(ValueError):CycloneModel(4,use_masks=True)(torch.randn(1,4,64,64))
    with pytest.raises(ValueError):model.predict(torch.zeros(1,4,64,64),torch.zeros(1,4,64,64))
    with pytest.raises(ValueError):observed_quality(x,torch.full_like(x,2))


def test_gate_and_local_pooling():
    gate=ReliabilityGate(4)
    x=torch.randn(2,4,8,8);mask=torch.ones_like(x,dtype=torch.bool);mask[0,2]=False;mask[1]=False
    x[0,2]=float("nan")
    gated,weights=gate(x,mask)
    assert torch.isfinite(gated).all() and torch.isfinite(weights).all()
    assert weights[0,2]==0 and weights[0].sum().item()==pytest.approx(1.) and weights[1].eq(0).all()
    assert gated[0,2].eq(0).all() and gated[1].eq(0).all()
    pool=LocalGlobalPooling(112,64);assert pool(torch.randn(2,112,13,13)).shape==(2,64)
    with pytest.raises(ValueError):pool(torch.randn(2,112,3,3))


def test_dropout_keeps_observed_mask_and_last_available():
    x=torch.randn(2,4,8,8);mask=torch.zeros_like(x,dtype=torch.uint8);mask[0,2,1,1]=1
    keep=mask.clone();dropout=ModalityDropout([1,1,1,1],partial_probability=1,partial_fraction=.9)
    dropout.train();out,effective,q=dropout(x,mask)
    assert torch.equal(mask,keep) and torch.equal(q["observed_mask"],keep.bool())
    assert effective[0].any() and not effective[1].any()
    assert torch.all(out[~effective]==0) and not (effective&~keep.bool()).any()
    dropout.eval();_,effective_eval,_=dropout(x,mask);assert torch.equal(effective_eval,keep.bool())


def test_rank_consistency_and_boundaries():
    head=CoralHead(32); logits=head(torch.randn(6,32));p=category_probabilities(logits)
    assert logits.shape==(6,7) and p.shape==(6,8)
    assert (logits[:,:-1]>=logits[:,1:]).all() and (p>=0).all()
    torch.testing.assert_close(p.sum(1),torch.ones(6))
    for i,value in enumerate(THRESHOLDS):
        for target in (value-0.001,value,value+0.001):
            cumulative=ordinal_targets(torch.tensor([target]));decoded=int(decode_ordinal(cumulative*2-1))
            assert CATEGORY_NAMES[decoded]==vmax_to_category(target)
        assert ordinal_targets(torch.tensor([float(value)])).sum()==i+1
    with pytest.raises(ValueError):ordinal_targets(torch.tensor([float('nan')]))


def test_loss_components_differentiable_and_exclude_invalid():
    pred=torch.tensor([45.,65.,999.],requires_grad=True)
    logits=CoralHead(4)(torch.randn(3,4))
    outputs={"vmax":pred,"ordinal_logits":logits,"eligible":torch.tensor([True,True,False])}
    target=torch.tensor([40.,70.,float('nan')]);loss=MultiTaskLoss(1.,1.,.2,intensity_weights=[1,2,1,2,3],class_weights=[1]*8)
    result=loss(outputs,target);assert set(result)=={'total','regression','ordinal','consistency'}
    assert all(torch.isfinite(x) and x>=0 for x in result.values())
    torch.testing.assert_close(result['total'],result['regression']+result['ordinal']+.2*result['consistency'])
    result['total'].backward(); assert torch.isfinite(pred.grad).all() and pred.grad[2]==0
    assert loss({**outputs,'eligible':torch.zeros(3,dtype=torch.bool)},target) is None
    plain=MultiTaskLoss()({**outputs,'ordinal_logits':None},target);assert plain['ordinal']==0 and plain['consistency']==0


def test_all_invalid_batch_skips_forward_and_update():
    class Never(nn.Module):
        def __init__(self):super().__init__();self.weight=nn.Parameter(torch.ones(1))
        def forward(self,*args):raise AssertionError('All-invalid batch must not reach CNN')
    model=Never();optimizer=torch.optim.AdamW(model.parameters());scaler=torch.amp.GradScaler('cuda',enabled=False)
    x=torch.zeros(2,4,64,64);mask=torch.zeros_like(x,dtype=torch.uint8)
    record=train_or_evaluate_batch((x,torch.tensor([30.,40.]),mask,{}),model,MultiTaskLoss(),ModalityDropout([0]*4),optimizer,scaler,torch.device('cpu'),5.,True)
    assert record['eligible']==0 and record['excluded_all_invalid']==2 and record['loss'] is None and not record['updated']
    assert not optimizer.state and model.weight.item()==1


def test_finite_gradient_and_parameter_update():
    model=CycloneModel(4,True,True,True,True).train();optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3)
    scaler=torch.amp.GradScaler('cuda',enabled=False);x=torch.randn(3,4,64,64);mask=torch.ones_like(x,dtype=torch.uint8);mask[1]=0
    before=model.regression.weight.detach().clone()
    record=train_or_evaluate_batch((x,torch.tensor([35.,999.,90.]),mask,{}),model,MultiTaskLoss(1,1,.2),ModalityDropout([.1]*4),optimizer,scaler,torch.device('cpu'),5.,True)
    assert record['eligible']==2 and record['excluded_all_invalid']==1 and record['updated'] and not record['nonfinite_gradient']
    assert not torch.equal(model.regression.weight,before)
    assert record['output_shapes']['embedding']==[2,1344]


def test_checkpoint_restore_and_smoke_isolation(tmp_path):
    torch.manual_seed(5);random.seed(5)
    model=nn.Linear(2,1);optimizer=torch.optim.AdamW(model.parameters(),lr=.01)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,patience=0,factor=.5);scaler=torch.amp.GradScaler('cuda',enabled=False)
    x=torch.ones(2,2);model(x).sum().backward();optimizer.step();scheduler.step(1.);scheduler.step(2.)
    progress={'epoch':1,'best_val_mae':1.,'bad_epochs':1,'optimizer_updates':1}; provenance={'id':'E2'}
    path=tmp_path/'checkpoint.pt';save_checkpoint(path,model,optimizer,scheduler,scaler,progress,provenance,'smoke')
    expected_random=torch.rand(1);expected_python=random.random();expected=model(x).detach().clone()
    m2=nn.Linear(2,1);o2=torch.optim.AdamW(m2.parameters());s2=torch.optim.lr_scheduler.ReduceLROnPlateau(o2);sc2=torch.amp.GradScaler('cuda',enabled=False)
    restored=restore_checkpoint(path,m2,o2,s2,sc2,provenance,'smoke')
    assert restored==progress and o2.param_groups[0]['lr']==optimizer.param_groups[0]['lr'] and len(o2.state)==len(optimizer.state)
    assert s2.state_dict()==scheduler.state_dict() and sc2.state_dict()==scaler.state_dict()
    torch.testing.assert_close(m2(x),expected);torch.testing.assert_close(torch.rand(1),expected_random);assert random.random()==expected_python
    with pytest.raises(ValueError):restore_checkpoint(path,m2,o2,s2,sc2,provenance,'full')
    with pytest.raises(FileExistsError):save_checkpoint(path,model,optimizer,scheduler,scaler,progress,provenance,'smoke')


def test_config_and_train_only_smoke_cohort():
    cfg,index,stats,weights,quality,provenance=read_artifacts();train,val=smoke_rows(index,quality)
    assert len(train)==8 and len(val)==4 and train.split.eq('train').all() and val.split.eq('val').all()
    assert not set(train.ID)&set(val.ID)
    for name in ('E0','E1','E2'):
        config=load_experiment(name);model,loss,dropout,probs=build_components(config,weights)
        assert model.channels==(3 if name=='E0' else 4)
        assert (any(p>0 for p in probs))==(name=='E2')
    assert [load_experiment(name)['training'] for name in ('E0','E1','E2')].count(load_experiment('E0')['training'])==3


def test_common_eligible_cohort_excludes_pmw_only():
    model=CycloneModel(4,use_masks=True).eval();optimizer=torch.optim.AdamW(model.parameters());scaler=torch.amp.GradScaler('cuda',enabled=False)
    x=torch.randn(2,4,64,64);mask=torch.zeros_like(x,dtype=torch.uint8);mask[0,0]=1;mask[1,3]=1
    record=train_or_evaluate_batch((x,torch.tensor([40.,50.]),mask,{}),model,MultiTaskLoss(),ModalityDropout([0]*4),optimizer,scaler,torch.device('cpu'),5.,False)
    assert record['eligible']==2 and record['common_eligible']==1
    assert record['common_absolute_error_sum']<=record['absolute_error_sum']


def test_all_invalid_inference_does_not_call_backbone(monkeypatch):
    model=CycloneModel(4,use_masks=True,gated=True,ordinal=True).eval()
    def fail(*args,**kwargs):
        raise AssertionError('All-invalid inference must not call the model')
    monkeypatch.setattr(model,'forward',fail)
    x=torch.zeros(2,4,201,201)
    result=model.predict(x,torch.zeros_like(x,dtype=torch.uint8))
    assert all(row['status']=='insufficient_data' and row['vmax_knots'] is None for row in result)

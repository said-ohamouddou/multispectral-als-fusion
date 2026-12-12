"""Matched capacity, true cross-sensor fusion, masks, gradients and compatibility."""
import copy
import json
from pathlib import Path

import pytest
import torch
import yaml

from backbonds import build_model_from_cfg
from backbonds.fastkan_fusion import FastKANSensorFusion
from backbonds.mlp_attention_fusion import MLPSensorFusion, AttentionSensorFusion
from backbonds.torch_fast_kan import FastKANLayer
from utils.fusion_parameters import fusion_parameter_count
from utils.local_fusion_data import SENSORS
from test_fastkan_fusion import data

CLASSES={'mlp':MLPSensorFusion,'attention':AttentionSensorFusion}


@pytest.fixture
def stats(tmp_path):
    torch.set_num_threads(2);torch.manual_seed(31)
    path=tmp_path/'stats.json'
    path.write_text(json.dumps(dict(version=1,fit_subset='train',manifest_sha256='test',
                                    sensors={s:dict(mean=[0],std=[1]) for s in SENSORS})))
    return str(path)


@pytest.mark.parametrize('kind',['mlp','attention'])
def test_parameter_matching_and_no_kan_blocks(stats,kind):
    m=CLASSES[kind](stats)
    count=sum(p.numel() for p in m.parameters())
    assert count=={'mlp':283,'attention':282}[kind]   # Optech Titan widths
    assert abs(count-283)/283<.005
    assert not any(isinstance(block,FastKANLayer) for block in m.modules())
    cfg=dict(NAME='BackboneWithFusion',fusion=dict(type=kind))
    assert fusion_parameter_count(cfg)==count
    assert sum(p.numel() for p in FastKANSensorFusion(stats).parameters())==fusion_parameter_count(dict(NAME='BackboneWithFusion',fusion=dict(type='fastkan')))==283


@pytest.mark.parametrize('kind',['mlp','attention'])
@pytest.mark.parametrize('backbone',['PointNet'])
def test_real_backbones_backward_and_checkpoints(stats,kind,backbone,tmp_path):
    cfg=dict(NAME='BackboneWithFusion',num_classes=3,
             fusion=dict(type=kind,statistics_path=stats),
             backbone=dict(NAME=backbone,emb_dims=32,dropout=0.,feature_transform=False,label_smoothing=.1,k=4))
    model=build_model_from_cfg(cfg);batch=data();out=model(batch)
    assert out.shape==(2,3)
    loss,_=model.get_loss_acc(out,torch.tensor([0,1]));loss.backward()
    for encoder in model.fusion.encoders:
        assert encoder.mlp[0].weight.grad.abs().sum()>0
    for param in model.fusion.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()
    assert model.fusion.gate.weight.grad.abs().sum()>0
    branch=model.fusion.context.mlp[0] if kind=='mlp' else model.fusion.feedforward[0]
    assert branch.weight.grad.abs().sum()>0
    model.eval();checkpoint=tmp_path/'model.pth';torch.save({'base_model':model.state_dict()},checkpoint)
    restored=build_model_from_cfg(cfg).eval();restored.load_model_from_ckpt(checkpoint)
    torch.testing.assert_close(restored(batch),model(batch))
    other=copy.deepcopy(cfg);other['fusion']['type']='fastkan'
    with pytest.raises(ValueError,match='different fusion architecture'):
        build_model_from_cfg(other).load_model_from_ckpt(checkpoint)


@pytest.mark.parametrize('kind',['mlp','attention'])
def test_masks_all_missing_cross_sensor_and_permutation(stats,kind):
    model=CLASSES[kind](stats).eval();batch=data();n=7
    expected=model(batch)
    changed=copy.deepcopy(batch);changed['sensor_1064_feats'][...,0]+=10
    assert (model(changed)[:,:n,3:6]-expected[:,:n,3:6]).abs().max()>1e-6
    perm=torch.tensor([4,0,6,1,3,2,5]);shuffled=copy.deepcopy(batch)
    for key in shuffled:
        if key.startswith('sensor_1064_'):shuffled[key]=shuffled[key][:,perm]
    order=torch.cat([torch.arange(n),n+perm,torch.arange(2*n,3*n)])
    torch.testing.assert_close(model(shuffled),expected[:,order],atol=1e-6,rtol=1e-5)
    batch['sensor_1064_origin'].zero_();batch['sensor_1550_origin'][:,:2]=0
    before=model(batch);changed=copy.deepcopy(batch)
    changed['sensor_1064_feats'].fill_(float('nan'));changed['sensor_1550_feats'][:,:2]=float('nan')
    torch.testing.assert_close(model(changed),before)
    for s in SENSORS:batch[f'sensor_{s}_origin'].zero_()
    out=model(batch);assert torch.isfinite(out).all()
    torch.testing.assert_close(out[...,3:6],torch.zeros_like(out[...,3:6]))
    # Batched attention must handle an empty tree alongside a nonempty one.
    for s in SENSORS:batch[f'sensor_{s}_origin'][1]=1
    out=model(batch);assert torch.isfinite(out).all()
    torch.testing.assert_close(out[0,:,3:6],torch.zeros_like(out[0,:,3:6]))


def test_paper_configs_share_training_settings():
    """Fixed and learnable paper configs differ only in data and model, not in training."""
    root=Path(__file__).resolve().parents[1]
    for name in [f'{b}{v}' for b in ('pointtransformer','pointnet','pointnet2','pointtransformerv2') for v in ('','_weighted')]:
        fixed=yaml.safe_load((root/f'cfgs/fixed-fusion-paper/{name}.yml').read_text())
        learn=yaml.safe_load((root/f'cfgs/learnable-fusion-paper/{name}.yml').read_text())
        for key in ('optimizer','scheduler','max_epoch','total_bs','step_per_update','npoints',
                    'val_freq','grad_norm_clip','augmentation','augmentation_params'):
            assert fixed[key]==learn[key], key
        assert fixed['max_epoch']==fixed['scheduler']['kwargs']['epochs']
        assert fixed['model']['label_smoothing']==learn['model']['backbone']['label_smoothing']==0.0
        assert fixed['model'].get('class_weights')==learn['model'].get('class_weights')
        assert learn['model']['fusion']['type'] in ('fastkan','mlp','attention')


def test_attention_uses_three_keys_and_mlp_encoders_are_identical(stats):
    mlp=MLPSensorFusion(stats).eval();attention=AttentionSensorFusion(stats).eval()
    attention.encoders.load_state_dict(mlp.encoders.state_dict())
    mlp.alpha.data.zero_();attention.alpha.data.zero_()
    batch=data(n=1024)
    shapes=[]
    hook=attention.attention.register_forward_pre_hook(lambda _,args:shapes.append((args[0].shape,args[1].shape)))
    with torch.no_grad():
        torch.testing.assert_close(attention(batch),mlp(batch))
    hook.remove()
    assert shapes==[(torch.Size([2,3072,3]),torch.Size([2,3,3]))]


def test_main_experiment_backbones_match_pointtransformer():
    """Optech Titan 2048-point main experiment: same data, schedule, augmentation, loss and effective batch as PointTransformer."""
    root=Path(__file__).resolve().parents[1]
    for folder in ('fixed-fusion-paper','learnable-fusion-paper'):
        for v in ('','_weighted'):
            ref=yaml.safe_load((root/f'cfgs/{folder}/pointtransformer{v}.yml').read_text())
            for b in ('pointnet','pointnet2','pointtransformerv2'):
                cfg=yaml.safe_load((root/f'cfgs/{folder}/{b}{v}.yml').read_text())
                for key in ('optimizer','scheduler','max_epoch','npoints','val_freq','grad_norm_clip','augmentation','augmentation_params'):
                    assert cfg[key]==ref[key], (folder, b, key)
                assert cfg['total_bs']*cfg['step_per_update']==ref['total_bs']*ref['step_per_update']
                # Same split and data (95/5) for every backbone
                assert [cfg['dataset'][s]['_base_'] for s in ('train','val','test')]==\
                       [ref['dataset'][s]['_base_'] for s in ('train','val','test')], (folder, b)
                if folder=='learnable-fusion-paper':
                    assert cfg['model']['fusion']==ref['model']['fusion']

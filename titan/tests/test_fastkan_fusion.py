"""FastKAN fusion's data masking, context dependence, gradients and checkpoints."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import torch
from backbonds import build_model_from_cfg
from backbonds.fastkan_fusion import FastKANSensorFusion
from backbonds.torch_fast_kan import FastKANLayer
from utils.local_fusion_data import SENSORS


def data(n=7):
    result={}
    for s in SENSORS:
        for field,width in [('xyz',3),('feats',1),('rn',1)]:
            result[f'sensor_{s}_{field}']=torch.randn(2,n,width)
        result[f'sensor_{s}_origin']=torch.ones(2,n,1)
    return result


class FastKANFusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(27)
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'stats.json'
        self.path.write_text(json.dumps(dict(version=1,fit_subset='train',manifest_sha256='fixture',sensors={s:dict(mean=[1],std=[2]) for s in SENSORS})))

    def cfg(self,name='PointNet'):
        return dict(NAME='BackboneWithFusion',num_classes=3,fusion=dict(type='fastkan',statistics_path=str(self.path),num_grids=4),backbone=dict(NAME=name,emb_dims=32,dropout=0.,feature_transform=False,label_smoothing=.1,k=4))

    def test_real_backbones_backward_and_frozen_grids(self):
        for name in ('PointNet',):
            model=build_model_from_cfg(self.cfg(name));out=model(data())
            self.assertEqual(tuple(out.shape),(2,3))
            loss,_=model.get_loss_acc(out,torch.tensor([0,1]));loss.backward()
            for encoder in model.fusion.encoders:
                self.assertGreater(encoder.spline_linear.weight.grad.abs().sum().item(),0)
            for param in (model.fusion.context.spline_linear.weight,model.fusion.gate.weight,model.fusion.alpha):
                self.assertTrue(torch.isfinite(param.grad).all());self.assertGreater(param.grad.abs().sum().item(),0)
            model.set_epoch(1);model.set_epoch(20)
            self.assertFalse(any(name.endswith('grid') for name,_ in model.named_parameters()))
            self.assertTrue(any(name.endswith('grid') for name,_ in model.named_buffers()))

    def test_missing_and_padding_cannot_contaminate_context(self):
        model=FastKANSensorFusion(str(self.path)).eval();batch=data()
        batch['sensor_1064_origin'].zero_()
        batch['sensor_1550_origin'][:,:2]=0
        expected=model(batch)
        changed=copy.deepcopy(batch)
        changed['sensor_1064_feats'].fill_(1e8)
        changed['sensor_1550_feats'][:,:2]=1e8
        torch.testing.assert_close(model(changed),expected)
        self.assertTrue(torch.isfinite(expected).all())
        torch.testing.assert_close(expected[:,7:14,3:6],torch.zeros(2,7,3))
        for s in SENSORS:batch[f'sensor_{s}_origin'].zero_()
        out=model(batch)
        self.assertTrue(torch.isfinite(out).all())
        torch.testing.assert_close(out[...,3:6],torch.zeros(2,21,3))

    def test_context_really_exchanges_sensor_information(self):
        model=FastKANSensorFusion(str(self.path)).eval();batch=data()
        before=model(batch)[:,:7,3:6]
        changed=copy.deepcopy(batch);changed['sensor_1064_feats'][...,0]+=10
        after=model(changed)[:,:7,3:6]
        self.assertGreater((before-after).abs().max().item(),1e-6)
        model.alpha.data.zero_()
        torch.testing.assert_close(model(batch)[:,:7,3:6],model(changed)[:,:7,3:6])

    def test_permutation_equivariance_and_no_context_ablation(self):
        model=FastKANSensorFusion(str(self.path)).eval();batch=data();expected=model(batch)
        perm=torch.tensor([4,0,6,1,3,2,5]);changed=copy.deepcopy(batch)
        for key in changed:
            if key.startswith('sensor_1064_'):changed[key]=changed[key][:,perm]
        order=torch.cat([torch.arange(7),7+perm,torch.arange(14,21)])
        torch.testing.assert_close(model(changed),expected[:,order],atol=1e-6,rtol=1e-5)
        simple=FastKANSensorFusion(str(self.path),use_context=False).eval()
        self.assertEqual(tuple(simple(batch).shape),(2,21,7))
        self.assertFalse(hasattr(simple,'context'))
        self.assertFalse(hasattr(simple,'gate'))

    def test_checkpoint_roundtrip_and_type_rejection(self):
        model=build_model_from_cfg(self.cfg()).eval();other=build_model_from_cfg(self.cfg()).eval()
        path=Path(self.tmp.name)/'checkpoint.pth';torch.save({'base_model':model.state_dict()},path)
        other.load_model_from_ckpt(path);batch=data();torch.testing.assert_close(model(batch),other(batch))
        cfg=self.cfg();cfg['fusion']=dict(type='mlp',statistics_path=str(self.path))
        with self.assertRaisesRegex(ValueError,'different fusion architecture'):
            build_model_from_cfg(cfg).load_model_from_ckpt(path)

    def test_scalar_inputs_reach_the_nonlinear_branches(self):
        # Titan: one attribute per channel. A LayerNorm over one channel would turn the
        # spline (and MLP) branch into a constant; the encoders must skip it.
        from backbonds.mlp_attention_fusion import MLPSensorFusion
        x=torch.linspace(-2,2,9)[:,None]
        for encoder in (FastKANSensorFusion(str(self.path)).encoders[0],):
            self.assertIsInstance(encoder.layernorm,torch.nn.Identity)
            basis=encoder.spline_linear(encoder.rbf(encoder.layernorm(x)).view(9,-1))
            self.assertGreater(basis.std(0).max().item(),1e-3)
        block=MLPSensorFusion(str(self.path)).encoders[0]
        self.assertIsInstance(block.layernorm,torch.nn.Identity)
        self.assertGreater(block.mlp(block.layernorm(x)).std(0).max().item(),1e-4)
        self.assertNotIsInstance(FastKANSensorFusion(str(self.path)).context.layernorm,torch.nn.Identity)

    def test_bad_grids_rejected(self):
        with self.assertRaises(ValueError):FastKANLayer(1,3,num_grids=1)


if __name__=='__main__':unittest.main()

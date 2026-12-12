import ast
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, cohen_kappa_score, matthews_corrcoef

from utils.training_metrics import (ClassificationAccumulator, TrainingMetrics,
    classification_metrics, atomic_json, start_metrics, publish_evaluation)


class MetricsTests(unittest.TestCase):
    def test_scores_match_sklearn_and_fixed_class_order(self):
        truth, pred = [0, 0, 1, 2, 2], [0, 1, 1, 1, 2]
        result = classification_metrics(truth, pred, ['a', 'b', 'c', 'absent'])
        for key, expected in [('accuracy', accuracy_score(truth, pred)),
                              ('balanced_accuracy', balanced_accuracy_score(truth, pred)),
                              ('kappa', cohen_kappa_score(truth, pred)),
                              ('mcc', matthews_corrcoef(truth, pred))]:
            self.assertAlmostEqual(result[key], expected)
        for name, fn in [('precision', precision_score), ('recall', recall_score), ('f1', f1_score)]:
            for average in ('macro', 'weighted', 'micro'):
                self.assertAlmostEqual(result[name + '_' + average], fn(truth, pred, labels=range(4), average=average, zero_division=0))
        self.assertEqual(result['per_class'][3]['support'], 0)
        self.assertEqual(np.asarray(result['confusion_matrix']).shape, (4, 4))

    def test_unequal_batches_and_padding_deduplication(self):
        logits = torch.tensor([[3., 0.], [0., 2.], [1., 0.]])
        labels = torch.tensor([0, 1, 1])
        meter = ClassificationAccumulator(['a', 'b'])
        meter.update(logits[:2], labels[:2], torch.tensor(2.))
        meter.update(logits[2:], labels[2:], torch.tensor(5.))
        summary = meter.compute()
        self.assertAlmostEqual(summary['loss'], 3.)
        self.assertAlmostEqual(summary['cross_entropy'], torch.nn.functional.cross_entropy(logits, labels).item(), places=6)
        evaluation = ClassificationAccumulator(['a', 'b'], deduplicate=True)
        evaluation.update(logits, labels, sample_ids=['A', 'B', 'C'])
        evaluation.update(logits[:1], labels[:1], sample_ids=['A'])
        self.assertEqual(evaluation.compute()['n_samples'], 3)

    def test_strict_json_and_undefined_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'metrics.json'
            atomic_json(path, {'array': np.array([1., np.nan]), 'tensor': torch.tensor(2.), 'inf': float('inf')})
            self.assertEqual(json.loads(path.read_text()), {'array': [1., None], 'tensor': 2., 'inf': None})
            self.assertIsNone(classification_metrics([0], [0], ['a', 'b'])['kappa'])

    def test_history_resume_archive_and_final(self):
        metadata = dict(model='BackboneWithFusion', backbone='PointNet', seed=42,
                        split={'hash': 'same'}, class_names=['a', 'b'])
        with tempfile.TemporaryDirectory() as tmp:
            recorder = TrainingMetrics(tmp, metadata)
            recorder.record_epoch(1, {'loss': 1.}, None, [0.1], 2.)
            recorder.record_epoch(2, {'loss': 0.5}, {'accuracy': 0.8}, [0.01], 3., True)
            recorder.record_epoch(3, {'loss': 0.4}, {'accuracy': 0.7}, [0.01], 3.)
            resumed = TrainingMetrics(tmp, metadata, resume=True, start_epoch=3)
            self.assertEqual([r['epoch'] for r in resumed.history], [1, 2])
            resumed.record_epoch(3, {'loss': 0.3}, None, [0.001], 1.)
            resumed.test_predictions = [dict(sample_id='A', label=0, prediction=0)]
            resumed.finish('ckpt-best.pth', 2, test={'accuracy': 0.75})
            final = json.loads((Path(tmp) / 'final_metrics.json').read_text())
            self.assertEqual(final['best_validation']['accuracy'], 0.8)
            self.assertEqual(final['table_row']['accuracy'], 0.75)
            self.assertEqual(final['checkpoint_epoch'], 2)
            self.assertTrue((Path(tmp) / 'test_predictions.json').exists())
            TrainingMetrics(tmp, metadata)
            self.assertEqual(len(list((Path(tmp) / 'metrics_archive').glob('*/metrics_history.json'))), 1)

    def test_non_writer_rank_does_not_create_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp) / 'rank1'
            recorder=TrainingMetrics(path, {}, enabled=False)
            recorder.record_epoch(1, {}, None, [0.1], 1.)
            recorder.finish()
            self.assertFalse(path.exists())

    def test_real_fusion_runner_writes_history_and_final_test(self):
        self._exercise_runner(fusion=True)

    def test_fusion_accumulation_tail_matches_full_batch_update(self):
        self._exercise_runner(fusion=True, accumulation=3)

    def _exercise_runner(self, fusion, accumulation=1):
        # Execute the actual runner functions, bypassing imports of optional CUDA
        # extensions. Only the model/data infrastructure is a small CPU fixture.
        import os, time, math
        from sklearn.metrics import confusion_matrix
        source = Path(__file__).resolve().parents[1] / 'tools' / 'runner_finetune_multisensor.py'
        tree=ast.parse(source.read_text())
        functions=[n for n in tree.body if isinstance(n, ast.FunctionDef)]

        class Config(dict):
            def __getattr__(self, key):
                try: return self[key]
                except KeyError as exc: raise AttributeError(key) from exc
        class Dataset(torch.utils.data.Dataset):
            classes=['a','b','c']
            segment_ids=['A_1','A_2','A_3','A_4']
            def __len__(self): return 4
            def __getitem__(self, i):
                if fusion:
                    data = {'sensor_1550_feats': torch.tensor([[i, 1., 2., 3.]]), 'label': torch.tensor(i % 3)}
                else:
                    data = (torch.tensor([[i, 1., 2., 3.]]).expand(1024, 4).clone(), torch.tensor(i % 3))
                return 'tree', self.segment_ids[i], data
        built_models=[]
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.linear=torch.nn.Linear(4,3)
                self.initial_state={k:v.detach().clone() for k,v in self.state_dict().items()}
                built_models.append(self)
            def forward(self, x): return self.linear((x['sensor_1550_feats'] if isinstance(x,dict) else x).mean(1))
            def get_loss_acc(self, logits, labels):
                return torch.nn.functional.cross_entropy(logits, labels), (logits.argmax(-1)==labels).float().mean()*100
        class CPUParallel(torch.nn.Module):
            def __init__(self, module): super().__init__(); self.module=module
            def forward(self, *args, **kwargs): return self.module(*args, **kwargs)
        class Metric:
            def __init__(self, acc): self.acc=acc
            def better_than(self, other): return self.acc >= other.acc
        class Tracker:
            def __init__(self,*a,**kw): pass
            def update(self,*a,**kw): pass
            def update_history(self,*a,**kw): pass
        class Progress:
            def __init__(self, iterable, **kwargs): self.iterable=iterable
            def __iter__(self): return iter(self.iterable)
            def set_postfix(self,*a,**kw): pass
        class Average:
            def __init__(self,*a): self.values=[]
            def update(self, x): self.values.append(x)
            def avg(self, i=None):
                value=np.mean(self.values,axis=0)
                return value if i is None else value[i]
        def optimizer(model, cfg):
            opt=torch.optim.SGD(model.parameters(),lr=0.01)
            return opt,torch.optim.lr_scheduler.StepLR(opt,step_size=1)
        def checkpoint(model,opt,epoch,metrics,best,prefix,args,logger=None):
            torch.save({'base_model':model.state_dict(),'epoch':epoch},Path(args.experiment_path)/(prefix+'.pth'))
        builder=SimpleNamespace(dataset_builder=lambda *a:(None,torch.utils.data.DataLoader(Dataset(),batch_size=2)),
                                model_builder=lambda cfg:Model(),build_opti_sche=optimizer,save_checkpoint=checkpoint)
        scope=dict(torch=torch,nn=torch.nn,np=np,os=os,time=time,math=math,tqdm=Progress,builder=builder,
                   get_logger=lambda *a:None, train_transforms=lambda x:x,
                   misc=SimpleNamespace(fps=lambda x,n:x[:,:n]),
                   pointnet2_utils=SimpleNamespace(furthest_point_sample=lambda x,n:torch.arange(n).expand(len(x),n),
                       gather_operation=lambda x,idx:torch.gather(x,2,idx[:,None,:].expand(-1,x.shape[1],-1))),
                   print_log=lambda *a,**k:None,AverageMeter=Average,Acc_Metric=Metric,ValidationMetricsTracker=Tracker,
                   balanced_accuracy_score=balanced_accuracy_score,f1_score=f1_score,cohen_kappa_score=cohen_kappa_score,
                   matthews_corrcoef=matthews_corrcoef,confusion_matrix=confusion_matrix,
                   ClassificationAccumulator=ClassificationAccumulator,start_metrics=start_metrics,publish_evaluation=publish_evaluation)
        exec(compile(ast.Module(body=functions,type_ignores=[]),str(source),'exec'),scope)
        with tempfile.TemporaryDirectory() as tmp:
            cfg=Config(model=Config(NAME='BackboneWithFusion',num_classes=3),dataset=Config(train={},val={},test={}),
                       max_epoch=2,augmentation='none',grad_norm_clip=1.,npoints=1024,step_per_update=accumulation)
            args=SimpleNamespace(experiment_path=tmp,ckpts=None,use_gpu=False,distributed=False,resume=False,
                                 local_rank=0,val_freq=2,seed=42,log_name='test')
            with patch.object(torch.Tensor,'cuda',lambda self,*a,**k:self), patch.object(torch.nn.Module,'cuda',lambda self,*a,**k:self), patch.object(torch.nn,'DataParallel',CPUParallel):
                scope['run_net'](args,cfg)
            if accumulation == 3:
                import copy
                actual=built_models[0]
                expected=copy.deepcopy(actual); expected.load_state_dict(actual.initial_state)
                batch=next(iter(torch.utils.data.DataLoader(Dataset(),batch_size=4)))[2]
                for lr in [0.01,0.001]:
                    opt=torch.optim.SGD(expected.parameters(),lr=lr)
                    opt.zero_grad()
                    loss,_=expected.get_loss_acc(expected(batch),batch['label'])
                    loss.backward(); torch.nn.utils.clip_grad_norm_(expected.parameters(),1.)
                    opt.step()
                for name,param in actual.named_parameters():
                    torch.testing.assert_close(param,dict(expected.named_parameters())[name],rtol=1e-5,atol=1e-6)
            history=json.loads((Path(tmp)/'metrics_history.json').read_text())['epochs']
            self.assertEqual([r['epoch'] for r in history],[1,2])
            self.assertIsNone(history[0]['validation'])
            self.assertEqual(history[-1]['validation']['n_samples'],4)
            self.assertEqual(history[0]['train']['loss_type'],'training_objective')
            final=json.loads((Path(tmp)/'final_metrics.json').read_text())
            self.assertEqual(final['checkpoint_epoch'],2)
            self.assertEqual(final['test']['n_samples'],4)
            self.assertEqual(len(json.loads((Path(tmp)/'test_predictions.json').read_text())['samples']),4)


if __name__ == '__main__':
    unittest.main()

"""Regression coverage for the final-run integrity and reporting fixes."""
import copy
import json
import numpy as np
import pytest
from easydict import EasyDict
from utils.local_fusion_data import manifest_hash
from utils.helials_benchmark_split import make_manifest
from utils.experiment_provenance import file_sha256
from datasets.HeliALSBenchmarkDataset import check_data_provenance
from scripts.check_run_config import relevant
from tools.metrics_tracker import Acc_Metric, ValidationMetricsTracker


def test_changed_validation_or_test_cannot_reuse_completed_config():
    cfg={'dataset':{phase:{'_base_':{'SPLIT_PATH':'a'},'others':{'subset':phase,'bs':16}}
                    for phase in ['train','val','test']},'val_freq':1}
    for phase in ['val','test']:
        changed=copy.deepcopy(cfg);changed['dataset'][phase]['_base_']['SPLIT_PATH']='different'
        assert relevant(cfg)!=relevant(changed)
    changed=copy.deepcopy(cfg);changed['val_freq']=2
    assert relevant(cfg)!=relevant(changed)
    changed=copy.deepcopy(cfg);changed['dataset']['val']['others']['bs']=32
    assert relevant(cfg)==relevant(changed)  # main resolves this from total_bs



def test_metadata_rejects_changed_file_and_changed_split(tmp_path):
    records={f'A_{i}':{'species_code':1,'original_test_set_flag':int(i>=20)} for i in range(25)}
    m=make_manifest(records,.1,2)
    hashes={}
    for sid in records:
        f=tmp_path/f'{sid}.npy';np.save(f,np.zeros((8,16),dtype=np.float32));hashes[f.name]=file_sha256(f)
    meta=dict(seed=2,val_fraction=.1,split='split.json',points=8,manifest_sha256=manifest_hash(m),file_sha256=hashes)
    (tmp_path/'metadata.json').write_text(json.dumps(meta))
    cfg=EasyDict(DATA_PATH=str(tmp_path),SPLIT_PATH='split.json',subset='train')
    check_data_provenance(cfg,m,points=8)
    f=tmp_path/f"{m['splits']['train'][0]}.npy";np.save(f,np.ones((8,16),dtype=np.float32))
    with pytest.raises(ValueError,match='content differs'):check_data_provenance(cfg,m,points=8)
    meta['manifest_sha256']='wrong';(tmp_path/'metadata.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError,match='bound to this split'):check_data_provenance(cfg,m,points=8)


def test_tracker_ties_follow_actual_checkpoint_rule_and_coefficients():
    t=ValidationMetricsTracker(2,['a','b'])
    truth=np.array([0,0,1,1]);p=np.array([0,0,1,0])
    assert t.update(1,75.,75.,p,truth)
    assert Acc_Metric(75.).better_than(Acc_Metric(75.))
    assert t.update(2,75.,75.,p,truth)
    assert t.best_acc_epoch==2
    assert abs(t.kappa_at_best_acc-.5)<1e-12


def test_unfingerprinted_cache_rejected_even_when_argmax_matches(tmp_path):
    from scripts.vote_pointtransformer import read_verified_cache
    p=tmp_path/'legacy.npz'
    np.savez(p,sample_ids=['A'],labels=[0],probs=[[.9,.1]],epoch=1,class_names=['a','b'],ckpt_sha256='x')
    with pytest.raises(ValueError,match='unverified'):read_verified_cache(tmp_path,p,signature='new')


def test_verified_cache_rejects_changed_ground_truth_and_class_order(tmp_path):
    from scripts.vote_pointtransformer import read_verified_cache
    p=tmp_path/'cache.npz'
    doc={'class_names':['a','b'],'samples':[{'sample_id':'A','label':0,'prediction':0}]}
    (tmp_path/'test_predictions.json').write_text(json.dumps(doc))
    def save(labels,classes):
        np.savez(p,sample_ids=['A'],labels=labels,probs=[[.9,.1]],epoch=1,class_names=classes,
                 ckpt_sha256='x',inference_sha256='new')
    save([0],['a','b']);assert read_verified_cache(tmp_path,p,signature='new')['epoch']==1
    save([1],['a','b'])
    with pytest.raises(ValueError,match='labels'):read_verified_cache(tmp_path,p,signature='new')
    save([0],['b','a'])
    with pytest.raises(ValueError,match='class order'):read_verified_cache(tmp_path,p,signature='new')


def test_main_rejects_legacy_or_mixed_test_routing():
    from main import validate_paper_data_config
    from utils.config import cfg_from_yaml_file,resolve_seed_placeholders
    cfg=resolve_seed_placeholders(cfg_from_yaml_file('cfgs/fixed-fusion-paper/pointtransformer.yml'),2)
    validate_paper_data_config(cfg)
    bad=copy.deepcopy(cfg);bad.dataset.val._base_.NAME='TreeSpeciesDatasetHELIALS'
    with pytest.raises(ValueError,match='dataset type'):validate_paper_data_config(bad)
    bad=copy.deepcopy(cfg);bad.dataset.test._base_.SPLIT_PATH='other.json'
    with pytest.raises(ValueError,match='same verified'):validate_paper_data_config(bad)


def test_completion_records_selected_checkpoint_bytes(tmp_path):
    from utils.training_metrics import TrainingMetrics
    checkpoint=tmp_path/'ckpt-best.pth'
    checkpoint.write_bytes(b'selected validation checkpoint')
    recorder=TrainingMetrics(tmp_path, {'model':'fixture','class_names':['a','b']})
    recorder.finish(checkpoint=str(checkpoint),checkpoint_epoch=2,
                    test={'accuracy':.5})
    final=json.loads((tmp_path/'final_metrics.json').read_text())
    assert final['checkpoint_sha256']==file_sha256(checkpoint)
    checkpoint.write_bytes(b'different checkpoint')
    assert final['checkpoint_sha256']!=file_sha256(checkpoint)

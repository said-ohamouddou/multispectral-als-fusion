"""Read-only final-paper checks. Never launches training or evaluates trained test accuracy.

Default: all five seeds, four backbones, plain/weighted configs, and both data formats.
--full-data also checks every fixed .npy tensor. Dataset constructors always check file hashes.
Exit 0 means technical checks passed for the COMMON 95/5 protocol, not exact paper replication.
"""
from pathlib import Path
import sys,json,argparse
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from datasets import build_dataset_from_cfg
from utils.config import cfg_from_yaml_file,resolve_seed_placeholders
from utils.helials_split import read_source
from utils.helials_benchmark_split import make_manifest,load_manifest
from utils.experiment_provenance import file_sha256,source_fingerprints
from utils.training_metrics import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full-data',action='store_true')
    p.add_argument('--output',type=Path,default=ROOT/'logs/preflight.json')
    args=p.parse_args()
    result=dict(protocol='Optech Titan; common 95/5; 2048 points; 200 epochs; batch 16; validation OA selection',
                exact_paper_replication=False,passed=False,failures=[],datasets={},configs={},
                methodological_limits=['Fixed versus learned changes the input pipeline as well as fusion.',
                    'Origin masks exclude radiometric/context contributions, not geometric rows.',
                    'The reference paper uses different PointNet/PointNet++ protocols.',
                    'Prior test exposure and physical-tree duplication are not certified by this check.'])
    keys=['optimizer','scheduler','max_epoch','npoints','total_bs','step_per_update','val_freq','grad_norm_clip','augmentation','augmentation_params']
    reference=None
    for bb in ['pointtransformer','pointnet','pointnet2','pointtransformerv2']:
        for suffix in ['', '_weighted']:
            fixed=cfg_from_yaml_file(str(ROOT/f'cfgs/fixed-fusion-paper/{bb}{suffix}.yml'))
            learned=cfg_from_yaml_file(str(ROOT/f'cfgs/learnable-fusion-paper/{bb}{suffix}.yml'))
            for kind,c in [('fixed',fixed),('learned',learned)]:
                try:
                    protocol={k:c.get(k) for k in keys}
                    if reference is None:reference=protocol
                    assert protocol==reference, 'Training protocol differs'
                    assert c.max_epoch==200 and c.npoints==2048 and c.total_bs==16 and c.step_per_update==1
                    assert c.val_freq==1 and c.model.num_classes==9
                    assert c.model.get('class_weights')==('inverse_frequency' if suffix else None)
                    for phase in ['train','val','test']:
                        d=c.dataset[phase];assert d.others.subset==phase
                        assert d._base_.val_ratio==.05
                        assert d._base_.SPLIT_PATH=='data/splits/titan_trainval5_seed{seed}.json'
                    assert not c.get('ckpts') and c.model.get('freeze_fusion_epochs',0)==0
                    result['configs'][f'{bb}{suffix}/{kind}']='passed'
                except Exception as e:result['failures'].append(f'{bb}{suffix}/{kind}: {e}')
            a=dict(fixed.model);b=dict(learned.model.backbone)
            for key in ['channels_input','num_classes','class_weights']:a.pop(key,None);b.pop(key,None)
            if a!=b:result['failures'].append(f'{bb}{suffix}: backbone configs differ between fixed and learned')
    records=read_source(ROOT/'preprocessing/training-and-test-segments-with-species.csv')
    for seed in [2,4,8,16,32]:
        try:
            m=load_manifest(ROOT/f'data/splits/titan_trainval5_seed{seed}.json')
            assert m==make_manifest(records,.05,seed)
            assert m['counts']==dict(train=1012,val=53,test=5261)
            ids=[set(m['splits'][s]) for s in ['train','val','test']]
            assert not (ids[0]&ids[1] or ids[0]&ids[2] or ids[1]&ids[2])
            assert set.union(*ids)==set(records)
            stats=[]
            for kind,folder in [('fixed','fixed-fusion-paper'),('sensors','learnable-fusion-paper')]:
                cfg=resolve_seed_placeholders(cfg_from_yaml_file(str(ROOT/f'cfgs/{folder}/pointtransformer.yml')),seed)
                sizes={}
                for phase in ['train','val','test']:
                    d=cfg.dataset[phase];ds=build_dataset_from_cfg(d._base_,d.others)
                    sizes[phase]=len(ds)
                    assert ds.segment_ids==m['splits'][phase]
                    assert list(ds.label)==[records[s]['species_code']-1 for s in ds.segment_ids]
                    if kind=='fixed' and args.full_data:
                        for f in ds.files:
                            a=np.load(f,allow_pickle=False)
                            assert a.shape==(2048,7) and np.isfinite(a).all(),f
                            assert np.max(np.abs(a[:,:3].mean(0)))<1e-5,f
                            r=np.linalg.norm(a[:,:3],axis=1).max()
                            assert abs(float(r)-1)<2e-6 or r==0,f
                            assert a[:,3:6].min()>=0 and a[:,3:6].max()<=1,f
                            assert np.all(a[:,6]==a[:,6].astype(int)),f
                assert sizes==m['counts']
                data_folder=ROOT/cfg.dataset.train._base_.DATA_PATH
                meta=json.loads((data_folder/'metadata.json').read_text())
                stats.append(meta['attribute_scaling']['statistics'])
                result['datasets'][f'{kind}/seed{seed}']=dict(counts=sizes,metadata_sha256=file_sha256(data_folder/'metadata.json'),
                    payload_files=len(meta['file_sha256']),full_tensor_check=kind=='fixed' and args.full_data)
            assert stats[0]==stats[1], 'Fixed and sensor percentile scaling differs'
        except Exception as e:result['failures'].append(f'seed{seed}: {type(e).__name__}: {e}')
        atomic_json(args.output,result)
        print('checked seed',seed,flush=True)
    result['source_sha256']=source_fingerprints()
    result['config_sha256']={str(f.relative_to(ROOT)):file_sha256(f) for f in sorted((ROOT/'cfgs').rglob('*.yml'))}
    result['passed']=not result['failures']
    atomic_json(args.output,result)
    print(json.dumps({'passed':result['passed'],'failures':result['failures'],'protocol':result['protocol']},indent=2))
    return 0 if result['passed'] else 1

if __name__=='__main__':raise SystemExit(main())

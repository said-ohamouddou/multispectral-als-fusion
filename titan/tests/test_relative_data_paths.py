"""Dataset metadata must survive moving the project and changing the shell cwd."""
import copy
import csv
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from easydict import EasyDict

from utils import helials_split as paths
from preprocessing import preprocess_paper_fixed as prep
from datasets.HeliALSBenchmarkDataset import HeliALSBenchmarkFixedDataset, HeliALSPaperSensorDataset


def test_project_relative_paths_preserve_symlinks_and_ignore_cwd(tmp_path, monkeypatch):
    root=tmp_path/'project';root.mkdir()
    elsewhere=tmp_path/'elsewhere';elsewhere.mkdir()
    external=tmp_path/'external';external.mkdir()
    (root/'data').symlink_to(external,target_is_directory=True)
    monkeypatch.setattr(paths,'PROJECT_ROOT',root)
    monkeypatch.chdir(elsewhere)
    assert paths.project_relative_path(root/'data'/'tree.npy')=='data/tree.npy'
    assert paths.project_relative_path('data/tree.npy')=='data/tree.npy'
    assert paths.project_path('data/tree.npy')==root/'data'/'tree.npy'
    assert paths.project_relative_path(external/'tree.npy')=='../external/tree.npy'


def test_generated_datasets_load_after_move_and_still_reject_wrong_folder(tmp_path, monkeypatch):
    root=tmp_path/'original';root.mkdir()
    cache=root/'data/cache';cache.mkdir(parents=True)
    raw=root/'preprocessing/raw';raw.mkdir(parents=True)
    (cache/'settings.json').write_text(json.dumps({'input':str(raw)}))
    (cache/'complete.json').write_text(json.dumps({'trees':8,'settings':{'input':str(raw)}}))
    csv_path=root/'preprocessing/source.csv'
    with csv_path.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['test_site_name','segment_id','species_code','test_set_flag'])
        for i in range(8):w.writerow(['A',i,1,int(i>=6)])
    for i in range(8):
        np.savez(cache/f'A_{i}.npz',xyz=np.arange(18,dtype=np.float32).reshape(6,3),
                 feats=np.arange(18,dtype=np.float32).reshape(6,3)+i,
                 return_number=np.ones(6),scanner=np.repeat([1,2,3],2))
    monkeypatch.setattr(paths,'PROJECT_ROOT',root)
    monkeypatch.chdir(tmp_path)
    common=dict(seed=2,points=6,split_path='data/split.json',cache='data/cache',
                csv='preprocessing/source.csv',val_fraction=.25,fps=prep.cpu_fps)
    prep.build_seed(output='data/fixed',**common)
    prep.build_sensor_seed(output='data/sensors',**common)
    for kind in ['fixed','sensors']:
        meta=json.loads((root/f'data/{kind}/metadata.json').read_text())
        assert meta['prepared_cache']=='data/cache'
        assert meta['split']=='data/split.json'
        assert meta['prepare_settings']['input']=='preprocessing/raw'
    stats_path=root/'data/sensors/fusion_stats.json'
    assert json.loads(stats_path.read_text())['data_path']=='data/sensors'
    assert prep.cache_ready('data/cache')
    assert prep.is_built('data/fixed',2,6,val_fraction=.25)
    assert prep.is_sensor_built('data/sensors',2,6,val_fraction=.25)
    moved=tmp_path/'relocated';shutil.move(root,moved)
    monkeypatch.setattr(paths,'PROJECT_ROOT',moved)
    assert prep.cache_ready('data/cache')
    for phase,count in [('train',4),('val',2),('test',2)]:
        cfg=EasyDict(DATA_PATH='data/fixed',SPLIT_PATH='data/split.json',N_POINTS=6,
                     PREPROCESSING='paper_fixed',subset=phase,seed=2,val_ratio=.25)
        fixed=HeliALSBenchmarkFixedDataset(cfg);assert len(fixed)==count
        assert fixed[0][2][0].shape==(6,7)
        cfg.DATA_PATH='data/sensors';cfg.POINTS_PER_SENSOR=[2,2,2]
        cfg.NORMALIZATION_PATH='data/sensors/fusion_stats.json'
        sensors=HeliALSPaperSensorDataset(cfg);assert len(sensors)==count
        assert sensors[0][2]['sensor_1550_feats'].shape==(2,1)
    stats_path=moved/'data/sensors/fusion_stats.json'
    stats=json.loads(stats_path.read_text());stats['data_path']='data/wrong'
    stats_path.write_text(json.dumps(stats))
    with pytest.raises(ValueError,match='different input folder'):
        HeliALSPaperSensorDataset(cfg)


def test_prepare_reuses_equivalent_absolute_settings_as_relative(tmp_path, monkeypatch):
    root=tmp_path/'project';root.mkdir()
    raw=root/'preprocessing/raw';raw.mkdir(parents=True);(raw/'A_0.las').touch()
    monkeypatch.setattr(paths,'PROJECT_ROOT',root)
    monkeypatch.chdir(tmp_path)
    class Pool:
        def __init__(self,*args):pass
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def imap_unordered(self,fn,tasks,chunksize):
            return iter((f.stem,'cached',None) for f,*_ in tasks)
    monkeypatch.setattr(prep.mp,'Pool',Pool)
    args=SimpleNamespace(cache=Path('data/cache'),input=Path('preprocessing/raw'),
                         voxel_size=.05,radius=1.,neighbours=8,workers=1)
    prep.run_prepare(args)
    f=root/'data/cache/settings.json';settings=json.loads(f.read_text())
    assert settings['input']=='preprocessing/raw'
    legacy=copy.deepcopy(settings);legacy['input']=str(raw);f.write_text(json.dumps(legacy))
    prep.run_prepare(args)
    assert json.loads(f.read_text())==settings
    completed=json.loads((root/'data/cache/complete.json').read_text())
    assert completed['settings']['input']=='preprocessing/raw'

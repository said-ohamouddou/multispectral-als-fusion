from tools import finetune_test_run_net as finetune_test
from tools import finetune_multisensor_run_net as finetune_multisensor
from utils import parser, dist_utils, misc
from utils.logger import get_root_logger, print_log
from utils.config import get_config, resolve_seed_placeholders, log_config_to_file, log_args_to_file
import sys
import time
import os
import torch



def prepare_seed_data(config, seed, logger=None):
    """Build this seed's split and data first when the dataset config asks for it.

    PREPROCESSING: paper_fixed (static 7D, Optech Titan) or paper_sensors (per-scanner pools for
    learnable fusion) data are generated per seed by preprocessing/preprocess_paper_fixed.py;
    existing complete data is reused.
    """
    done = set()
    for split in ('train', 'val', 'test'):
        base = (config.dataset.get(split) or {}).get('_base_') or {}
        kind = base.get('PREPROCESSING')
        if kind is None:
            continue
        key = (kind, base.DATA_PATH, base.SPLIT_PATH)
        if key in done:
            continue
        done.add(key)
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'preprocessing'))
        import preprocess_paper_fixed as prep
        from utils.helials_split import project_path
        common = dict(output=project_path(base.DATA_PATH), split_path=project_path(base.SPLIT_PATH),
                      val_fraction=float(base.val_ratio), log=lambda message: print_log(message, logger=logger))
        if kind == 'paper_fixed':
            prep.ensure_seed_data(seed, int(base.N_POINTS), **common)
        elif kind == 'paper_sensors':
            points = sum(int(n) for n in base.POINTS_PER_SENSOR)
            if [int(n) for n in base.POINTS_PER_SENSOR] != prep.split_points(points):
                raise ValueError(f'POINTS_PER_SENSOR must be {prep.split_points(points)} for {points} points')
            prep.ensure_seed_sensor_data(seed, points, **common)
        else:
            raise ValueError(f'Unknown PREPROCESSING: {kind}')


def apply_fusion_override(config, fusion):
    """--fusion selects the learnable fusion module (fastkan, mlp, attention)."""
    if fusion is None:
        return
    if config.model.get('NAME') != 'BackboneWithFusion':
        raise ValueError('--fusion requires a learnable-fusion (BackboneWithFusion) config')
    config.model.fusion.type = fusion


def validate_paper_data_config(config):
    """Reject accidental legacy test-pool validation or mixed dataset routing."""
    from utils.helials_split import project_path
    expected = ('HeliALSPaperSensorDataset' if config.model.NAME == 'BackboneWithFusion'
                else 'HeliALSBenchmarkFixedDataset')
    identity = None
    for phase in ('train', 'val', 'test'):
        entry = config.dataset[phase]
        base = entry._base_
        if base.NAME != expected or entry.others.subset != phase:
            raise ValueError(f'{phase}: final-paper dataset type/subset is inconsistent')
        current = (project_path(base.DATA_PATH).resolve(), project_path(base.SPLIT_PATH).resolve())
        if identity is None:
            identity = current
        elif current != identity:
            raise ValueError('Train/validation/test must use the same verified data build and split manifest')


def main():
    # args
    args = parser.get_args()
    # CUDA
    args.use_gpu = torch.cuda.is_available()
    if args.use_gpu:
        torch.backends.cudnn.benchmark = True
    # init distributed env first, since logger depends on the dist info.
    if args.launcher == 'none':
        args.distributed = False
    else:
        args.distributed = True
        dist_utils.init_dist(args.launcher)
        # re-set gpu_ids with distributed training mode
        _, world_size = dist_utils.get_dist_info()
        args.world_size = world_size
    # logger
    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    log_file = os.path.join(args.experiment_path, f'{timestamp}.log')
    logger = get_root_logger(log_file=log_file, name=args.log_name)
    # config
    config = get_config(args, logger = logger)
    # Seed-dependent split files and data folders, e.g. SPLIT_PATH: ..._seed{seed}.json
    config = resolve_seed_placeholders(config, args.seed)
    args.val_freq = args.val_freq if args.val_freq is not None else int(config.get('val_freq', 1))
    if args.val_freq < 1 or args.val_freq > config.max_epoch:
        raise ValueError('val_freq must be positive and no greater than max_epoch')
    config.val_freq = args.val_freq
    apply_fusion_override(config, args.fusion)
    if args.test or args.finetune_model:
        raise ValueError('Legacy --test/--finetune_model is not supported for the final paper protocol; '
                         'use --finetune_test and scripts/vote_pointtransformer.py')
    if args.resume:
        raise ValueError('Exact RNG/scheduler replay is not implemented; final paper runs must start fresh')
    if not args.distributed and torch.cuda.device_count() > 1:
        raise ValueError('Use one visible GPU (CUDA_VISIBLE_DEVICES) for the final paper protocol')
    validate_paper_data_config(config)
    prepare_seed_data(config, args.seed, logger)
    # batch size
    if args.distributed:
        assert config.total_bs % world_size == 0
        config.dataset.train.others.bs = config.total_bs // world_size
        if config.dataset.get('extra_train'):
            config.dataset.extra_train.others.bs = config.total_bs // world_size * 2
        config.dataset.val.others.bs = config.total_bs // world_size * 2
        if config.dataset.get('test'):
            config.dataset.test.others.bs = config.total_bs // world_size 
    else:
        config.dataset.train.others.bs = config.total_bs
        if config.dataset.get('extra_train'):
            config.dataset.extra_train.others.bs = config.total_bs * 2
        config.dataset.val.others.bs = config.total_bs * 2
        if config.dataset.get('test'):
            config.dataset.test.others.bs = config.total_bs 
    # log 
    log_args_to_file(args, 'args', logger = logger)
    log_config_to_file(config, 'config', logger = logger)
    logger.info(f'Distributed training: {args.distributed}')
    # set random seeds
    if args.seed is not None:
        logger.info(f'Set random seed to {args.seed}, '
                    f'deterministic: {args.deterministic}')
        misc.set_random_seed(args.seed + args.local_rank, deterministic=args.deterministic) # seed + rank, for augmentation
    if args.distributed:
        assert args.local_rank == torch.distributed.get_rank() 

    if getattr(args, 'finetune_test', False):
        if 'WithFusion' in config.model.NAME or 'LearnableFusion' in config.model.NAME:
            finetune_multisensor(args, config)
        else:
            finetune_test(args, config)
    else:
        raise SystemExit('Use --finetune_test.')


if __name__ == '__main__':
    main()

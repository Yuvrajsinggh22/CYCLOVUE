import json
from dataclasses import replace

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
from torchvision.models import efficientnet_b0

from src.config import load_config
from src.data.tcir_dataset import TCIRDataset
from src.models.multimodal import CycloneModel
from src.training.phase3c_cache import cache_sources
from src.training.phase3c_checkpoint import retain_epoch_checkpoint
from src.training.phase3c_pilot import select_common
from src.training.phase3c_train import validate_pilot
from src.training.experiment import load_experiment
from src.training.phase3c_runtime import EpochSampler, fine_tune_optimizer, runtime_settings


def test_batch_read_preserves_exact_random_order_and_quality(tmp_path):
    cfg = replace(load_config(), data_mode='local', local_root=tmp_path, tcir_files={'a': 'a.h5'})
    matrix = np.random.default_rng(42).normal(size=(5, 201, 201, 4)).astype(np.float32)
    matrix[2, :5, :5, 3] = 1e20
    matrix[1, :, :, 2] = np.nan
    with h5py.File(tmp_path / 'a.h5', 'w') as handle:
        handle['matrix'] = matrix
    rows = pd.DataFrame({'split': ['train'] * 5, 'source_file': ['a'] * 5, 'source_row_idx': range(5), 'Vmax': range(5)})
    stats = {'fit_split': 'train', 'selected_channels': [0, 1, 2, 3], 'mean': [0] * 4, 'std': [1] * 4}
    ds = TCIRDataset('train', rows, stats, cfg, input_mode='ir1_wv_vis_pmw', return_quality=True)
    order = [3, 1, 2, 0, 3]
    for actual, index in zip(ds.__getitems__(order), order):
        expected = ds[index]
        for a, b in zip(actual[:3], expected[:3]):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        for key in actual[3]:
            torch.testing.assert_close(actual[3][key], expected[3][key])
    ds.close()


def test_pretrained_adaptation_and_all_parameters_fine_tuned():
    source = efficientnet_b0(weights=None).state_dict()
    model = CycloneModel(4, True, True, True, True, backbone_state=source)
    stem = model.features[0][0].weight.detach()
    rgb = source['features.0.0.weight']
    torch.testing.assert_close(stem[:, :3], rgb)
    torch.testing.assert_close(stem[:, 3:4], rgb.mean(1, keepdim=True))
    assert stem[:, 4:].eq(0).all()
    torch.testing.assert_close(model.features[1][0].block[0][0].weight, source['features.1.0.block.0.0.weight'])
    optimizer = fine_tune_optimizer(model, runtime_settings(), torch.device('cpu'))
    assert {id(p) for g in optimizer.param_groups for p in g['params']} == {id(p) for p in model.parameters()}
    assert [g['lr'] for g in optimizer.param_groups] == [0.0001, 0.0003]


def test_sampler_full_random_permutation_and_pilot_selection():
    sampler = EpochSampler(range(101), 42, True)
    sampler.set_epoch(1)
    order = list(sampler)
    assert sorted(order) == list(range(101)) and list(sampler) == order
    sampler.set_epoch(2)
    assert sorted(sampler) == list(range(101)) and list(sampler) != order
    records = [{'experiment': e, 'batch_size': b, 'status': 'passed' if b != 64 or e == 'E0' else 'oom', 'estimated_epoch_seconds': 100 / b} for e in ('E0', 'E2') for b in (16, 32, 64)]
    assert select_common(records)[0] == 32


def test_optional_e1_preserved_and_requires_its_own_pilot(tmp_path, monkeypatch):
    config = load_experiment('E1')
    model = CycloneModel(4, **config['model'])
    assert sum(p.numel() for p in model.parameters()) == 4010269
    assert model.features[0][0].in_channels == 8 and model.ordinal is None
    assert config['training']['epochs'] == 20 and config['training']['early_stopping_patience'] == 5
    assert config['input_mode'] == 'ir1_wv_vis_pmw'
    records = [{'experiment': e, 'batch_size': b, 'status': 'passed' if e != 'E1' or b == 16 else 'oom',
                'estimated_epoch_seconds': 100 / b, 'peak_reserved_bytes': 10}
               for e in ('E2', 'E0', 'E1') for b in (16, 32, 64)]
    assert select_common(records)[0] == 64
    assert select_common(records, ('E2', 'E0', 'E1'))[0] == 16
    runtime = runtime_settings()
    cfg = replace(load_config(), data_mode='local')
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda _: 'test GPU')
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda: (1000, 1000))
    report = {'status': 'complete', 'cache_kind': 'dataset_direct', 'dataset_mode': 'local',
              'provenance': {}, 'pretrained': {}, 'runtime': runtime, 'device': 'cuda', 'gpu': 'test GPU',
              'torch': str(torch.__version__), 'selected_batch_size': 64, 'selected_workers': 0, 'results': records}
    path = tmp_path / 'pilot.json'
    path.write_text(json.dumps(report))
    assert validate_pilot(path, cfg, torch.device('cuda'), {}, {}, runtime, experiment='E0')[1] == 64
    with pytest.raises(ValueError, match='passing pilot'):
        validate_pilot(path, cfg, torch.device('cuda'), {}, {}, runtime, experiment='E1')
    assert validate_pilot(path, cfg, torch.device('cuda'), {}, {}, runtime, required_batch=16, experiment='E1')[1] == 16


def test_cache_authorization_capacity_and_reuse(tmp_path):
    source = tmp_path / 'source.h5'
    source.write_bytes(b'original content')
    destination = tmp_path / 'cache'
    with pytest.raises(PermissionError):
        cache_sources({'a': source}, destination)
    with pytest.raises(OSError):
        cache_sources({'a': source}, destination, approved=True, reserve_bytes=10**20)
    assert not (destination / source.name).exists()
    initial = cache_sources({'a': source}, destination, approved=True, reserve_bytes=0)
    assert initial['status'] == 'complete' and (destination / source.name).read_bytes() == source.read_bytes()
    repeated = cache_sources({'a': source}, destination, approved=True, reserve_bytes=0)
    assert repeated['new_bytes_required'] == 0 and repeated['copy_seconds_this_run'] == 0


def test_checkpoint_retention_and_historical_file_preserved(tmp_path):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
    scaler = torch.amp.GradScaler('cuda', enabled=False)
    provenance = {'phase': '3C'}
    (tmp_path / 'run_manifest.json').write_text(json.dumps({'mode': 'full', 'provenance': provenance}))
    historical = tmp_path / 'historical.pt'
    historical.write_bytes(b'historical')
    abandoned = tmp_path / 'epoch_0001_interrupted_staging.pt'
    abandoned.write_bytes(b'interrupted new run staging')
    for epoch in (1, 2, 3):
        retain_epoch_checkpoint(tmp_path, model, optimizer, scheduler, scaler, {'epoch': epoch, 'best_val_mae': 1.}, provenance, epoch == 1)
    assert historical.read_bytes() == b'historical'
    assert not abandoned.exists()
    assert torch.load(tmp_path / 'latest.pt', weights_only=True)['progress']['epoch'] == 3
    assert torch.load(tmp_path / 'backup.pt', weights_only=True)['progress']['epoch'] == 2
    assert torch.load(tmp_path / 'best_weights.pt', weights_only=True)['epoch'] == 1

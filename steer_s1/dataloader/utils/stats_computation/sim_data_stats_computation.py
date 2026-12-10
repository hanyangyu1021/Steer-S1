"""Compute sim canonical EEF statistics from the indexed population."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import h5py
import numpy as np
from steer_s1.dataloader.robotwin import robotwin_endpose_to_eef20
from steer_s1.dataloader.sim_data import select_records
from steer_s1.dataloader.utils.stats_computation.robotwin_stats_computation import (
    _ModeAccumulator, _pin_eef_rot6d_identity, atomic_save_stats_npy,
)


def read_episode(path):
    with h5py.File(path, 'r') as f:
        values = robotwin_endpose_to_eef20(
            f['endpose/left_endpose'][()], f['endpose/right_endpose'][()],
            f['endpose/left_gripper'][()], f['endpose/right_gripper'][()], 'canonical')
    if values.ndim != 2 or values.shape[1] != 20 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError(f'Invalid EEF episode: {path}')
    return values


def compute(dataset_dir, index_path, output, categories, workers=16, compare=None):
    root = Path(dataset_dir)
    index = Path(index_path) if index_path else root / 'meta/steerable_episodes_v1.json'
    original = index.read_bytes()
    payload = json.loads(original)
    records = select_records(payload['records'], 'train', 0., 42, categories)
    paths = [r['path'] for r in records]
    if len(set(paths)) != len(paths):
        raise ValueError('Duplicate indexed episodes')
    for p in paths:
        if Path(p).is_absolute() or '..' in Path(p).parts:
            raise ValueError(f'Unsafe indexed path: {p}')
    old = np.load(compare, allow_pickle=True).item()['eef'] if compare else None
    accumulator = _ModeAccumulator(20)
    groups = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('fork')) as pool:
        for i, (record, values) in enumerate(zip(records, pool.map(read_episode, (str(root / p) for p in paths), chunksize=8)), 1):
            accumulator.update(values)
            key = record['category'] + '/' + record['run']
            group = groups.setdefault(key, dict(episodes=0, rows=0, rows_outside=0, per_dim_outside=np.zeros(20,dtype=np.int64)))
            group['episodes'] += 1
            group['rows'] += len(values)
            if old is not None:
                outside = (values < np.asarray(old['min']) - 1e-6) | (values > np.asarray(old['max']) + 1e-6)
                group['rows_outside'] += int(outside.any(axis=1).sum())
                group['per_dim_outside'] += outside.sum(axis=0)
            if i % 500 == 0 or i == len(records):
                print(f'{i}/{len(records)} episodes, {accumulator.total_count} states', flush=True)
    stats = _pin_eef_rot6d_identity(accumulator.finalize())
    if index.read_bytes() != original:
        raise RuntimeError('Index changed during scan; refusing to publish stale statistics')
    result = dict(eef=stats, action_frame='canonical', source='sim_data',
                  num_timesteps=accumulator.total_count, num_episodes=len(records),
                  index_sha256=hashlib.sha256(original).hexdigest(),
                  categories=sorted(categories) if categories is not None else None,
                  pool='all indexed state rows; includes every next-state action target',
                  rot6d_identity=True)
    atomic_save_stats_npy(str(output), result)
    for g in groups.values():
        g['per_dim_outside'] = g['per_dim_outside'].tolist()
        g['fraction_rows_outside'] = g['rows_outside'] / g['rows']
    report = dict(index=str(index), index_sha256=result['index_sha256'], output=str(output),
                  compare=str(compare) if compare else None, episodes=len(records), rows=accumulator.total_count,
                  groups=groups, min=stats['min'].tolist(), max=stats['max'].tolist())
    Path(str(output)+'.report.json').write_text(json.dumps(report, indent=2)+'\n')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir',required=True)
    parser.add_argument('--index-path')
    parser.add_argument('--output',required=True)
    parser.add_argument('--categories',nargs='+',default=['parallel','pick_place','regrasp'])
    parser.add_argument('--workers',type=int,default=16)
    parser.add_argument('--compare')
    args=parser.parse_args()
    if Path(args.output).exists():
        raise FileExistsError(f'{args.output}: use a new versioned output to preserve old experiments')
    compute(args.dataset_dir,args.index_path,args.output,args.categories,args.workers,args.compare)


if __name__ == '__main__':
    main()

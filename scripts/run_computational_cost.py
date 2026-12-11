#!/usr/bin/env python3

import argparse
import copy
import csv
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import uuid

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
MODELS=("ccmsi","patchtst","itransformer","gpt4ts","timellm","calf")


def prepare_profile_data(config):
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader
    from data_provider.reproduction_csv import prepare_csv
    from utils.timefeatures import time_features

    path = Path(config['root_path']) / config['data_path']
    if not path.is_file():
        raise FileNotFoundError(f'Dataset not found: {path}. Set --data-root or --data-path to the downloaded CSV.')
    datasets, prototypes, metadata = prepare_csv(config)
    dates = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(path, usecols=['date'])['date'], errors='raise'))
    if dates.isna().any():
        raise ValueError(f'Dataset contains missing timestamps: {path}')
    marks = torch.as_tensor(time_features(dates, freq='h').T, dtype=torch.float32)
    batches = {}
    metadata['cost_batches'] = {}
    for split in ('train', 'test'):
        if len(datasets[split]) < config['batch_size']:
            raise ValueError(f'{split} contains fewer windows than batch-size={config["batch_size"]}')
        generator = torch.Generator().manual_seed(config['seed'])
        loader = DataLoader(datasets[split], batch_size=config['batch_size'], shuffle=False,
                            num_workers=0, generator=generator)
        inputs, targets, origins = next(iter(loader))
        input_indices = origins[:, None] + torch.arange(-config['seq_len'], 0)
        target_indices = origins[:, None] + torch.arange(config['pred_len'])
        batches[split] = tuple(tensor.to(config['device']) for tensor in
                              (inputs, targets, marks[input_indices], marks[target_indices]))
        metadata['cost_batches'][split] = {'selection': 'first_complete_batch',
                                           'forecast_origins': origins.tolist(),
                                           'input_shape': list(inputs.shape),
                                           'target_shape': list(targets.shape)}
    return batches, prototypes, metadata


def train_for_cost(args, name, config):
    from utils.reproduction import write_json

    directory = args.output_dir / name / 'training' / uuid.uuid4().hex
    directory.mkdir(parents=True, exist_ok=False)
    configuration = copy.deepcopy(config)
    environment = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    if name == 'ccmsi':
        configuration['output_dir'] = str(directory / 'runs')
        command = [sys.executable, str(ROOT / 'run_experiment.py'), '--config', str(directory / 'config.json')]
        working_directory = ROOT
        results = directory / 'runs'
        pattern = '*/metrics.json'
    else:
        environment.update(BASELINE_OUTPUT_ROOT=str(directory), BASELINE_SUITE='long_term')
        command = [sys.executable, '-m', 'suite.train', '--case-file', str(directory / 'config.json')]
        working_directory = ROOT / 'baseline_reproduction'
        results = directory / 'long_term/results'
        pattern = '*/result.json'
    write_json(directory / 'config.json', configuration)
    print(f'Training {name}; log: {directory / "training.log"}', flush=True)
    with (directory / 'training.log').open('w', encoding='utf-8') as log:
        subprocess.run(command, cwd=working_directory, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
    records = list(results.glob(pattern))
    if len(records) != 1:
        raise RuntimeError(f'Expected one completed training run in {results}')
    return records[0].parent


def load_trained_run(directory, name, expected, metadata):
    import math
    import torch
    from utils.reproduction import file_sha256

    record_path = directory / ('metrics.json' if name == 'ccmsi' else 'result.json')
    record = json.loads(record_path.read_text(encoding='utf-8'))
    if record.get('status') != ('measured' if name == 'ccmsi' else 'completed'):
        raise ValueError(f'Cost profiling requires a completed training run: {record_path}')
    saved = record['config']
    ignored = {'device', 'root_path', 'data_path', 'backbone_path', 'output_dir', 'centroid_cache_dir',
               'save_predictions', 'num_workers', 'eval_batch_size', 'collect_diagnostics',
               'case_id', 'implementation_sha256', 'evaluation_mode', 'target_data_paths'}
    for key, value in expected.items():
        if key in ignored:
            continue
        actual = saved.get(key)
        if key == 'baseline_resolved_config':
            paths = {'backbone_path', 'word_embedding_path', 'device'}
            actual = {field: item for field, item in (actual or {}).items() if field not in paths}
            value = {field: item for field, item in value.items() if field not in paths}
        if actual != value:
            raise ValueError(f'Trained configuration differs from cost experiment: {key}')
    if saved.get('max_train_batches', 0) or saved.get('max_eval_batches', 0):
        raise ValueError('Truncated training/evaluation cannot supply cost checkpoints')
    if name == 'ccmsi':
        from run_experiment import backbone_record
        data_hash = record['data_sha256']
        measured = record['metrics']
        count = measured['evaluated_windows']
        metrics = {key: measured[key] for key in ('MSE', 'MAE')}
        weights = backbone_record(expected)
    else:
        from baseline_reproduction.suite.provenance import pretrained_hashes
        data_hash = record['data_protocol']['train']['data_sha256']
        count = record['evaluation']['evaluated_samples']
        metrics = {key.upper(): record['metrics'][key] for key in ('mse', 'mae')}
        weights = pretrained_hashes(expected)
    if data_hash != metadata['file_sha256'] or count != metadata['sample_counts']['test']:
        raise ValueError('Completed run must use the same CSV and evaluate its complete test split')
    if any(not math.isfinite(value) or value < 0 for value in metrics.values()):
        raise ValueError('Invalid forecasting metrics in completed run')
    if record.get('backbone_sha256', {}) != weights:
        raise ValueError('Completed run requires the same pretrained weights')
    checkpoint_path = Path(record['checkpoint'])
    if not checkpoint_path.is_absolute():
        checkpoint_path = directory / checkpoint_path
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    checkpoint_config = checkpoint['config' if name == 'ccmsi' else 'case']
    record_config = {key: value for key, value in saved.items() if key != 'implementation_sha256'}
    if checkpoint_config != record_config or checkpoint.get('epoch', 0) < 1:
        raise ValueError('Checkpoint configuration differs from the completed run')
    if name != 'ccmsi' and checkpoint.get('backbone_sha256', {}) != weights:
        raise ValueError('Checkpoint requires the original pretrained weights')
    return checkpoint, {'weights': 'validation_selected_checkpoint', 'forecasting_metrics': metrics,
                        'trained_run': str(directory), 'checkpoint': str(checkpoint_path),
                        'checkpoint_sha256': file_sha256(checkpoint_path), 'backbone_sha256': weights}


def worker(args, name):
    import torch
    from utils.computational_cost import parameter_counts, profile_model
    from utils.reproduction import load_config, validate_config, set_random_seed
    from run_experiment import make_model
    c=validate_config(load_config(ROOT/f'configs/long_term/{args.dataset}.json',dict(device=args.device,
                       backbone_path=str(args.gpt2_path.resolve()),seed=args.seed)))
    if args.data_path is not None:
        c['root_path'] = str(args.data_path.parent)
        c['data_path'] = args.data_path.name
    else:
        c['root_path'] = str(args.data_root / Path(c['root_path']).relative_to('dataset'))
    set_random_seed(args.seed)
    case = c
    if name != 'ccmsi':
        sys.path.insert(0,str(ROOT/'baseline_reproduction'))
        from baselines.adapter import PaperBaseline, task_loss
        from public_grid import public_cases
        case=copy.deepcopy(next(x for x in public_cases('long_term') if x['model']==name and x['dataset']==args.dataset and x['pred_len']==96 and x['seed']==args.seed))
        case['backbone_path']=str(args.gpt2_path.resolve())
        case.update(root_path=c['root_path'],data_path=str(Path(c['root_path']) / c['data_path']),
                    device=args.device,target_data_paths={})
        arch=case['baseline_resolved_config']
        if any(case[key] != c[key] for key in ('seq_len', 'pred_len', 'enc_in')):
            raise ValueError('Cost dataset dimensions differ from the saved baseline configuration')
        if 'backbone_path' in arch:arch['backbone_path']=case['backbone_path']
    checkpoint = None
    provenance = {'weights': 'parameter_count_only', 'forecasting_metrics': None}
    metadata = {'purpose': 'parameter_counts'}
    if args.mode == 'profile':
        path = Path(c['root_path']) / c['data_path']
        if not path.is_file():
            raise FileNotFoundError(f'Dataset not found: {path}; set --data-root or --data-path')
        directory = args.trained_run.get(name)
        if directory is None:
            directory = train_for_cost(args, name, case)
        batches, _, metadata = prepare_profile_data({**c, 'batch_size': args.batch_size})
        checkpoint, provenance = load_trained_run(directory, name, case, metadata)
    if name == 'ccmsi':
        if checkpoint:
            model=make_model(c,[],metadata,checkpoint['model']['mode_centroids_patch'])
            model.load_state_dict(checkpoint['model'], strict=True)
            model.set_training_progress(checkpoint['progress'])
            model.set_gumbel_tau_progress(checkpoint['progress'])
            counts = parameter_counts(model)
        else:
            from transformers import AutoConfig
            from models.numerical_control import ccmsi_parameter_budget
            architecture = AutoConfig.from_pretrained(args.gpt2_path, local_files_only=True)
            if architecture.model_type != 'gpt2' or architecture.n_embd != c['hidden_size'] or architecture.n_layer < c['gpt_layers']:
                raise ValueError('Local GPT-2 configuration differs from the cost experiment')
            counts = {label: ccmsi_parameter_budget(c, basis, architecture.n_positions, architecture.vocab_size)
                      for label, basis in (('total_parameters', 'total'), ('trainable_parameters', 'trainable'))}
        def forward(m,inp,training):return m(inp[0],mode='train' if training else 'test')
        def objective(out,inp):
            pred,aux=out
            return torch.nn.functional.mse_loss(pred,inp[1])+aux
        optimizer=lambda ps:torch.optim.AdamW(ps,lr=c['learning_rate'],weight_decay=c['weight_decay'])
    else:
        model=PaperBaseline(case,torch.device(args.device))
        if checkpoint:
            if checkpoint.get('state_format', 'full') == 'full':
                model.load_state_dict(checkpoint['state_dict'], strict=True)
            elif checkpoint['state_format'] == 'trainable_and_buffers':
                missing, unexpected = model.load_state_dict(checkpoint['state_dict'], strict=False)
                frozen = {key for key, parameter in model.named_parameters() if not parameter.requires_grad}
                if unexpected or set(missing) - frozen:
                    raise ValueError('Incomplete or incompatible trained checkpoint')
            else:
                raise ValueError('Unsupported checkpoint format')
        if name == "timellm" and args.dataset == "Traffic":
            from baseline_reproduction.additional.activation_checkpoint import checkpoint_blocks
            checkpoint_blocks(model.model.llm_model.h)
        def forward(m,inp,training):
            return m(inp[0],mode='train' if training else 'eval',x_mark_enc=inp[2],x_mark_dec=inp[3])
        def objective(out,inp):
            pred,aux=out
            return task_loss(pred,inp[1],torch.ones_like(inp[1]),case)+aux
        optimizer=lambda ps:torch.optim.Adam(ps,lr=case['learning_rate'],weight_decay=case['weight_decay'])
        counts = parameter_counts(model)
    del checkpoint
    result=dict(model=name,protocol='trained-real-data-v5-cost',dataset=args.dataset,seq_len=c['seq_len'],pred_len=c['pred_len'],channels=c['enc_in'],
                batch_size=args.batch_size,seed=args.seed,mode=args.mode,**counts,
                **provenance,
                timellm_gradient_checkpointing=name == 'timellm' and args.dataset == 'Traffic')
    from utils.reproduction import environment_record
    result['environment'] = environment_record()
    if args.mode=='profile':
        result['data'] = metadata
        result.update(profile_model(model,batches['test'],forward,objective,optimizer,args.device,
                                    args.warmup,args.repeats,training_inputs=batches['train']))
    out=args.output_dir/name;out.mkdir(parents=True,exist_ok=True)
    (out/'cost.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k in {'model','total_parameters','trainable_parameters','mode'}}))


def aggregate_cost(args, names, seeds):
    rows = []
    for name in names:
        for seed in seeds:
            path = args.output_dir / f'seed_{seed}' / name / 'cost.json'
            result = json.loads(path.read_text(encoding='utf-8'))
            expected = dict(model=name, seed=seed, dataset=args.dataset, mode=args.mode,
                            batch_size=args.batch_size)
            if any(result.get(key) != value for key, value in expected.items()):
                raise ValueError(f'Cost record does not match the selected experiment: {path}')
            rows.append(dict(
                **expected, total_parameters=result['total_parameters'],
                trainable_parameters=result['trainable_parameters'],
                train_ms=result.get('training_iteration', {}).get('mean_ms'),
                inference_ms=result.get('inference', {}).get('mean_ms'),
                train_trial_std_ms=result.get('training_iteration', {}).get('std_ms'),
                inference_trial_std_ms=result.get('inference', {}).get('std_ms'),
                peak_training_bytes=result.get('training_iteration', {}).get('peak_allocated_bytes'),
                peak_inference_bytes=result.get('inference', {}).get('peak_allocated_bytes'),
                arithmetic_forward_flops=(result.get('arithmetic_flops', {}).get('estimated_forward_flops')
                    if result.get('arithmetic_flops', {}).get('status') == 'covered_arithmetic_estimate' else None),
                arithmetic_coverage=result.get('arithmetic_flops', {}).get('status'),
                partial_forward_flops=result.get('flops', {}).get('counted_forward_flops_per_batch'),
                MSE=(result.get('forecasting_metrics') or {}).get('MSE'),
                MAE=(result.get('forecasting_metrics') or {}).get('MAE'),
                checkpoint_sha256=result.get('checkpoint_sha256')))
    metrics = ('total_parameters', 'trainable_parameters', 'train_ms', 'inference_ms',
               'peak_training_bytes', 'peak_inference_bytes', 'arithmetic_forward_flops',
               'partial_forward_flops', 'MSE', 'MAE')
    summaries = []
    for name in names:
        selected = [row for row in rows if row['model'] == name]
        summary = dict(model=name, dataset=args.dataset, mode=args.mode,
                       batch_size=args.batch_size, seeds=','.join(map(str, seeds)),
                       n_seeds=len(seeds), sd_ddof=1)
        for metric in metrics:
            values = [row[metric] for row in selected]
            if any(value is not None and (not math.isfinite(value) or value < 0) for value in values):
                raise ValueError(f'Invalid {metric} for {name}')
            available = all(value is not None for value in values)
            mean = statistics.mean(values) if available else None
            sd = statistics.stdev(values) if available and len(values) > 1 else None
            summary[f'{metric}_mean'] = mean
            summary[f'{metric}_sd'] = sd
            summary[f'{metric}_mean_sd'] = f'{mean:.6g} ± {sd:.6g}' if sd is not None else None
        summaries.append(summary)
    for filename, records in (('per_seed.csv', rows), ('summary.csv', summaries)):
        with (args.output_dir / filename).open('w', encoding='utf-8', newline='') as output:
            writer = csv.DictWriter(output, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    (args.output_dir / 'summary.json').write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--models', default=','.join(MODELS))
    p.add_argument('--dataset', choices=('ETTh1', 'Traffic'), default='ETTh1')
    p.add_argument('--mode', choices=('counts', 'profile'), default='counts')
    p.add_argument('--gpt2-path', type=Path, default=ROOT / 'weights/gpt2')
    p.add_argument('--data-root', type=Path, default=ROOT / 'dataset')
    p.add_argument('--data-path', type=Path)
    p.add_argument('--trained-run', action='append', default=[], metavar='MODEL:SEED=DIRECTORY')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--batch-size', type=int, default=1)
    seed_options = p.add_mutually_exclusive_group()
    seed_options.add_argument('--seed', type=int, choices=(42, 43, 44))
    seed_options.add_argument('--seeds', default='42,43,44')
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--repeats', type=int, default=50)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--worker', choices=MODELS, help=argparse.SUPPRESS)
    args = p.parse_args()
    args.data_root = args.data_root.resolve()
    args.gpt2_path = args.gpt2_path.resolve()
    if args.data_path is not None:
        args.data_path = args.data_path.resolve()
    if args.output_dir is None:
        args.output_dir = ROOT / 'results/computational_cost' / args.dataset / args.mode / uuid.uuid4().hex
    args.output_dir = args.output_dir.resolve()
    if args.batch_size < 1 or args.warmup < 1 or args.repeats < 2:
        p.error('Require batch-size >= 1, warmup >= 1 and repeats >= 2')
    names = [s.strip() for s in args.models.split(',')]
    if not names or set(names) - set(MODELS) or len(names) != len(set(names)):
        p.error('Unsupported or repeated model')
    try:
        seeds = [args.seed] if args.seed is not None else [int(seed.strip()) for seed in args.seeds.split(',')]
    except ValueError:
        p.error('--seeds requires comma-separated integers')
    if not seeds or set(seeds) - {42, 43, 44} or len(seeds) != len(set(seeds)):
        p.error('Seeds must be distinct members of 42,43,44')
    if args.worker and (args.seed is None or args.dry_run):
        p.error('Workers require --seed and cannot use --dry-run')
    trained_runs = {}
    for item in args.trained_run:
        identifier, separator, directory = item.partition('=')
        model_name, seed_separator, seed_text = identifier.partition(':')
        if not seed_separator and len(seeds) != 1:
            p.error('Multiple seeds require --trained-run MODEL:SEED=DIRECTORY')
        try:
            seed = int(seed_text) if seed_separator else seeds[0]
        except ValueError:
            p.error('--trained-run requires an integer seed')
        key = (model_name, seed)
        if not separator or not directory or model_name not in names or seed not in seeds or key in trained_runs:
            p.error('--trained-run requires a distinct selected MODEL:SEED=DIRECTORY')
        trained_runs[key] = Path(directory).expanduser().resolve()
    if args.mode != 'profile' and trained_runs:
        p.error('--trained-run is only used with --mode profile')
    if args.worker:
        args.trained_run = {name: directory for (name, seed), directory in trained_runs.items()}
        worker(args, args.worker)
        return
    if not args.dry_run:
        destinations = [args.output_dir / f'seed_{seed}' / name for seed in seeds for name in names]
        if any(path.exists() for path in destinations) or (args.output_dir / 'manifest.json').exists():
            p.error('Output already contains cost runs; choose a fresh --output-dir')
        args.output_dir.mkdir(parents=True, exist_ok=True)
        manifest = dict(status='running', dataset=args.dataset, mode=args.mode, models=names, seeds=seeds,
                        batch_size=args.batch_size, warmup=args.warmup, repeats=args.repeats)
        (args.output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    for seed, name in ((seed, name) for seed in seeds for name in names):
        command = [sys.executable, str(Path(__file__).resolve()), '--worker', name,
                   '--dataset', args.dataset,
                   '--data-root', str(args.data_root),
                   '--mode', args.mode, '--gpt2-path', str(args.gpt2_path),
                   '--device', args.device, '--batch-size', str(args.batch_size),
                   '--seed', str(seed), '--warmup', str(args.warmup),
                   '--repeats', str(args.repeats), '--output-dir', str(args.output_dir / f'seed_{seed}')]
        if args.data_path is not None:
            command.extend(['--data-path', str(args.data_path)])
        if (name, seed) in trained_runs:
            command.extend(['--trained-run', f'{name}:{seed}={trained_runs[name, seed]}'])
        if args.dry_run:
            print(json.dumps(command))
            continue
        env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        subprocess.run(command, cwd=ROOT, env=env, check=True)
    if not args.dry_run:
        aggregate_cost(args, names, seeds)
        manifest['status'] = 'completed'
        (args.output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        print(f'Cost summaries: {args.output_dir}')


if __name__ == '__main__':
    main()

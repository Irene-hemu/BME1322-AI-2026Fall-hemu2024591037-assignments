"""Reference training protocol with explicit checkpoint and provenance contracts."""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import time
import threading
from pathlib import Path

import psutil
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

from data import CLASSES, MEAN, STD, DEFAULT_DATA, ROOT, RUNS, Derma, ReferenceLoader, load_arrays
from models import MODEL_TYPES, build_model, default_config
from helpers.evaluation import metrics
from helpers.artifacts import next_attempt


class MemorySampler:
    interval_seconds = 0.5

    def __init__(self,pid=None):
        self.process=psutil.Process(pid)
        self.peak_rss=0
        self.samples=0
        self.done=threading.Event()
        self.thread=threading.Thread(target=self._sample,daemon=True)

    def _sample(self):
        while not self.done.is_set():
            try:
                processes=[self.process]+self.process.children(recursive=True)
                resident=0
                for process in processes:
                    try:
                        resident+=process.memory_info().rss
                    except (psutil.NoSuchProcess,psutil.AccessDenied):
                        pass
                self.peak_rss=max(self.peak_rss,resident)
                self.samples+=1
            except psutil.NoSuchProcess:
                break
            self.done.wait(self.interval_seconds)

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self.done.set()
        self.thread.join()
        return dict(peak_rss_bytes=self.peak_rss,samples=self.samples,
                    sampling_seconds=self.interval_seconds,scope='parent and all data workers; sum of process RSS')


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    previous_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    outputs, labels = [], []
    for x, y in loader:
        outputs.append(model(x.to(device)).float().cpu())
        labels.append(y)
    torch.backends.cudnn.allow_tf32 = previous_tf32
    return torch.cat(outputs), torch.cat(labels).numpy()


def class_weights(labels, weighting):
    if weighting is None:
        return None
    if weighting != 'inverse_frequency':
        raise ValueError(f'Unknown weighting: {weighting}')
    counts = np.bincount(labels, minlength=len(CLASSES))
    if len(counts) != len(CLASSES) or np.any(counts == 0):
        raise ValueError('Inverse frequency requires all seven training classes')
    return torch.as_tensor(len(labels) / (len(CLASSES) * counts), dtype=torch.float32)


def run(model_name='cnn', seed=0, out=None, epochs=40, data=DEFAULT_DATA,
        fraction=1., mask='none', no_position=False, hidden=256, workers=4, weighting=None,
        threads=8, eval_workers=0):
    if threads < 1:
        raise ValueError('threads must be positive')
    torch.set_num_threads(threads)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    set_seed(seed)
    arrays = load_arrays(data)
    indices = np.arange(len(arrays['train_y']))
    if fraction < 1:
        indices = np.random.default_rng(0).permutation(indices)[:int(len(indices) * fraction)]
    loaders = (
        ReferenceLoader(Derma(arrays['train_x'][indices], arrays['train_y'][indices], True, mask=mask),
                   batch_size=128, shuffle=True, num_workers=workers, drop_last=True, pin_memory=True),
        ReferenceLoader(Derma(arrays['val_x'], arrays['val_y'], mask=mask), batch_size=256,
                        num_workers=eval_workers),
        DataLoader(Derma(arrays['test_x'], arrays['test_y'], mask=mask), batch_size=256,
                   num_workers=eval_workers))
    config = default_config(model_name,hidden=hidden)
    model = build_model(model_name, config).to(device)
    if no_position:
        if model_name != 'vit':
            raise ValueError('Position ablation requires ViT')
        with torch.no_grad():
            model.pos_embed.zero_()
        model.pos_embed.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=.05)
    total, warm = len(loaders[0]) * epochs, len(loaders[0]) * 3
    def multiplier(step):
        if step < warm:
            return (step + 1) / max(warm, 1)
        return .5 * (1 + math.cos(math.pi * (step-warm) / max(total-warm, 1)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, multiplier)
    weights = class_weights(arrays['train_y'][indices], weighting)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=.1).to(device)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    run_root = RUNS if threads == 8 else RUNS.parent / f'cpu_threads_{threads}'
    if out is None and model_name == 'res_cnn':
        out = ROOT / 'runs' / f'res_cnn_s{seed}'
        if out.exists():
            raise FileExistsError(f'{out} exists. Choose a new --out directory for a separate run.')
    destination = Path(out) if out is not None else next_attempt(run_root/f'{model_name}_s{seed}')
    destination.mkdir(parents=True, exist_ok=True)
    sources = (ROOT, ROOT/'helpers', ROOT/'extra')
    source_hashes = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                     for folder in sources for p in sorted(folder.glob('*.py'))}
    git_head = subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True).stdout.strip()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    best, best_state, best_epoch = -1., None, 0
    memory_sampler = MemorySampler().start()
    started = time.perf_counter()
    with (destination/'log.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['epoch','train_loss','val_acc','val_macro_f1','lr','seconds'])
        for epoch in range(epochs):
            model.train()
            loss_sum, count = 0., 0
            for x, y in loaders[0]:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda', enabled=device.type == 'cuda'):
                    loss = criterion(model(x), y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                scheduler.step()
                loss_sum += loss.item()*len(y)
                count += len(y)
            logits, labels = predict(model, loaders[1], device)
            pred = logits.argmax(1).numpy()
            score = float(f1_score(labels, pred, average='macro'))
            if score > best:
                best, best_state, best_epoch = score, copy.deepcopy(model.state_dict()), epoch+1
            elapsed = time.perf_counter()-started
            writer.writerow([epoch+1,loss_sum/count,float((pred==labels).mean()),score,opt.param_groups[0]['lr'],elapsed])
            stream.flush()
            print(f'{model_name} s{seed} {epoch+1}/{epochs} val_f1={score:.4f} seconds={elapsed:.1f}', flush=True)
    # Release persistent workers before starting the test loader on Windows.
    loaders[0].close()
    loaders[1].close()
    model.load_state_dict(best_state)
    logits, labels = predict(model, loaders[2], device)
    result = metrics(logits.softmax(1).numpy(), labels)
    memory_result = memory_sampler.stop()
    result.update(model=model_name, seed=seed, params=sum(p.numel() for p in model.parameters()),
                  best_epoch=best_epoch, best_val_macro_f1=best, seconds=time.perf_counter()-started,
                  device=str(device),peak_gpu_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else 0,
                  peak_rss_bytes=memory_result['peak_rss_bytes'])
    metadata = dict(model=model_name, model_config=config, classes=CLASSES, mean=MEAN, std=STD,
                    seed=seed, best_epoch=best_epoch, best_val_macro_f1=best, mask=mask,
                    no_position=no_position, fraction=fraction, train_indices=indices.tolist(),
                    epochs=epochs, workers=workers, data_sha256=hashlib.sha256(Path(data).read_bytes()).hexdigest(),
                    python=platform.python_version(), torch=str(torch.__version__), device=str(device),
                    platform=platform.platform(), threads=torch.get_num_threads(),
                    cpu_capability=torch.backends.cpu.get_cpu_capability(),
                    thread_env={k: os.getenv(k) for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')},
                    source_sha256=source_hashes,git_head=git_head,
                    eval_workers=eval_workers,
                    loader=f'reference-equivalent persistent workers; val/test workers={eval_workers}',
                    protocol=dict(optimizer='AdamW',lr=.001,weight_decay=.05,batch_size=128,
                                  warmup_epochs=3,scheduler='step cosine',label_smoothing=.1,
                                  selection='validation macro-F1',amp=device.type=='cuda'))
    if weighting:
        metadata.update(weighting=weighting)
        metadata['protocol']['class_weights'] = weights.tolist()
    checkpoint = dict(state_dict=best_state, **metadata)
    torch.save(checkpoint, destination/'best.tmp')
    (destination/'best.tmp').replace(destination/'best.pt')
    (destination/'config.json').write_text(json.dumps(metadata, indent=2))
    (destination/'metrics.json').write_text(json.dumps(result, indent=2))
    (destination/'memory.json').write_text(json.dumps(memory_result,indent=2))
    np.savez(destination/'test_predictions.npz', logits=logits.numpy(), labels=labels)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=MODEL_TYPES, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--threads', type=int, default=8, help='CPU threads (use --out for diagnostic runs)')
    parser.add_argument('--eval-workers', type=int, default=0, help='Data workers for validation and test')
    parser.add_argument('--out')
    parser.add_argument('--data', default=str(DEFAULT_DATA))
    args = parser.parse_args()
    run(model_name=args.model, seed=args.seed, epochs=args.epochs, out=args.out, data=args.data,
        threads=args.threads, eval_workers=args.eval_workers)

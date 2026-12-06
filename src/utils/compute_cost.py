import copy
import json
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode


def synchronize(device):
    if device.type == 'mps':
        torch.mps.synchronize()
    elif device.type == 'cuda':
        torch.cuda.synchronize()


def empty_cache(device):
    if device.type == 'mps':
        torch.mps.empty_cache()
    elif device.type == 'cuda':
        torch.cuda.empty_cache()


# Median wall time (ms) of fn over `repeats` runs, after `warmup` runs that are not timed
def median_ms(fn, device, repeats, warmup):
    times = []
    for i in range(warmup + repeats):
        synchronize(device)
        start = time.perf_counter()
        fn()
        synchronize(device)
        if i >= warmup:
            times.append(1000 * (time.perf_counter() - start))
    return float(np.median(times))


# Extra GPU memory (MB) that fn needs on top of what is already on the device (the model weights): activations,
# cycle / EP states, gradients. CUDA: peak allocated memory minus the memory before. MPS has no peak counter: the
# memory the Metal driver holds after fn (the allocator keeps the blocks it needed) minus before, from an empty
# cache. CPU: not measured.
def gpu_memory_mb(fn, device):
    if device.type == 'cuda':
        empty_cache(device)
        before = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        fn()
        synchronize(device)
        return (torch.cuda.max_memory_allocated(device) - before) / 2 ** 20
    if device.type == 'mps':
        synchronize(device)
        empty_cache(device)
        before = torch.mps.driver_allocated_memory()
        fn()
        synchronize(device)
        return (torch.mps.driver_allocated_memory() - before) / 2 ** 20
    return np.nan


# One training step's gradient, as in training: BP = forward + backward of the mixed loss; EP = ep_gradients
def training_step(model, images, labels_a, labels_b, lam, label_smoothing):
    if model.training_method == 'ep':
        return lambda: model.ep_gradients(images, labels_a, labels_b, lam)
    per_image_loss = nn.CrossEntropyLoss(label_smoothing=label_smoothing, reduction='none')

    def step():
        model.zero_grad(set_to_none=True)
        logits = model(images)
        (lam * per_image_loss(logits, labels_a) + (1 - lam) * per_image_loss(logits, labels_b)).mean().backward()

    return step


# A copy of the model for training-mode measurements (BN statistics, EP dropout masks and the loaded model stay
# untouched)
def training_copy(model, device):
    copied = copy.deepcopy(model).to(device).train()
    if model.training_method == 'ep':
        copied.dropout_generator = torch.Generator().manual_seed(0)
    return copied


# FLOPs per image (conv and linear layers, multiply and add counted separately: 1 MAC = 2 FLOPs), on the CPU:
# inference (eval mode, as at test) and one training step (BP: forward + backward; EP: all its phases)
def flops_per_image(model, images, labels_a, labels_b, lam, label_smoothing):
    images, labels_a, labels_b, lam = images.cpu(), labels_a.cpu(), labels_b.cpu(), lam.cpu()
    model = copy.deepcopy(model).cpu().eval()
    with FlopCounterMode(display=False) as counter, torch.inference_mode():
        model(images)
    inference = counter.get_total_flops()
    trainer = training_copy(model, torch.device('cpu'))
    with FlopCounterMode(display=False) as counter:
        training_step(trainer, images, labels_a, labels_b, lam, label_smoothing)()
    return inference / len(images), counter.get_total_flops() / len(images)


# Inference time per image (eval mode, batch of images), training-step time and training GPU memory of one model,
# measured alone on the device
def measure_model(model, images, labels_a, labels_b, lam, label_smoothing, device, inference_repeats=30,
                  training_repeats=10, warmup=3):
    images, labels_a, labels_b, lam = images.to(device), labels_a.to(device), labels_b.to(device), lam.to(device)
    result = {}

    evaluator = copy.deepcopy(model).to(device).eval()

    def infer():
        with torch.inference_mode():
            evaluator(images)

    result['inference per image (ms)'] = median_ms(infer, device, inference_repeats, warmup) / len(images)
    del evaluator
    empty_cache(device)

    trainer = training_copy(model, device)
    step = training_step(trainer, images, labels_a, labels_b, lam, label_smoothing)
    result['training memory (MB)'] = gpu_memory_mb(step, device)
    result['training step (ms)'] = median_ms(step, device, training_repeats, warmup)
    del trainer, step
    empty_cache(device)
    return result


# Hours for a whole training run (all epochs, with the evaluation after each epoch):
# from metrics.csv (column 'Epoch Time (s)') if it was logged, otherwise from the training notebook: the start and
# end time of the cell that calls trainer.fit (ExecuteTime), only if that cell ran every epoch from epoch 1 in one go.
def run_hours(metrics_path, notebook_path=None):
    metrics = pd.read_csv(metrics_path)
    if 'Epoch Time (s)' in metrics.columns:
        return metrics['Epoch Time (s)'].sum() / 3600
    if notebook_path is None:
        return None
    for cell in json.loads(Path(notebook_path).read_text())['cells']:
        if cell['cell_type'] != 'code' or 'trainer.fit(' not in ''.join(cell['source']):
            continue
        times = cell.get('metadata', {}).get('ExecuteTime', {})
        output = ''.join(''.join(o.get('text', '')) for o in cell.get('outputs', []) if o.get('output_type') == 'stream')
        if 'start_time' not in times or 'end_time' not in times or not re.search(r'Epoch 0*1/', output):
            return None
        start, end = (datetime.fromisoformat(times[key].replace('Z', '+00:00')) for key in ('start_time', 'end_time'))
        return (end - start).total_seconds() / 3600
    return None

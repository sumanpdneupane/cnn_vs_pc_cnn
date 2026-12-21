from contextlib import ExitStack, contextmanager

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from src.utils.evaluation import MODEL_COLORS, NOISE_IDS, NOISE_LABELS, NOISE_LEVELS, make_batch, save_figure
from src.utils.figures import SEED_COLORS, SEED_MARKERS, style_axis

# The PCCNN's cycles under noise: what the cycles (iterative inference) add on clean and on noisy images.
# Cycle 0 = one feedforward pass of the trained PCCNN (its own weights, trained through the cycles, so it is not the
# StandardCNN), cycles 1..7 = top-down prediction + bottom-up error correction. Same noisy images as the noise
# evaluation (fixed seed per image, src/utils/evaluation.py).


# Predicted class after every cycle 0..steps of each model, per image and condition: one row per image and condition,
# columns pred_c0..pred_c<steps>
@torch.no_grad()
def predictions_by_cycle(models, images, labels, device, conditions, steps=7, batch_size=64):
    parts = {name: [] for name in models}
    for noise, level in tqdm(conditions, desc='Conditions'):
        outputs = {name: [] for name in models}
        for start in range(0, len(images), batch_size):
            x = make_batch(images[start:start + batch_size], start, noise, level).to(device)
            for name, model in models.items():
                logits = model.iterative_inference(x, steps)
                outputs[name].append(torch.stack([l.argmax(dim=1) for l in logits], dim=1).cpu())
        for name, chunks in outputs.items():
            preds = torch.cat(chunks).numpy()
            frame = pd.DataFrame({'noise': noise, 'level': level, 'image': np.arange(len(images)),
                                  'label': labels.numpy()})
            for cycle in range(steps + 1):
                frame[f'pred_c{cycle}'] = preds[:, cycle]
            parts[name].append(frame)
    return {name: pd.concat(frames, ignore_index=True) for name, frames in parts.items()}


# % of images whose prediction after the last cycle equals the noise evaluation's prediction (same model and images)
def agreement_with_evaluation(by_cycle, evaluation, steps=7):
    merged = by_cycle.merge(evaluation[['noise', 'level', 'image', 'pred']], on=['noise', 'level', 'image'])
    if merged.empty:
        raise ValueError('No common rows: check the noise names and levels.')
    merged['same'] = merged[f'pred_c{steps}'] == merged['pred']
    return merged.groupby(['noise', 'level'], sort=False)['same'].mean().mul(100)


# Accuracy (%) after every cycle, per seed and condition, and RRR = noisy / clean accuracy after the same cycle
def accuracy_by_cycle(predictions, steps=7):
    rows = []
    for seed, p in predictions.items():
        for (noise, level), d in p.groupby(['noise', 'level'], sort=False):
            for cycle in range(steps + 1):
                rows.append({'seed': seed, 'noise': noise, 'level': level, 'cycle': cycle,
                             'accuracy': 100 * (d[f'pred_c{cycle}'] == d['label']).mean()})
    table = pd.DataFrame(rows)
    clean = table[table['noise'] == 'clean'].set_index(['seed', 'cycle'])['accuracy']
    keys = pd.MultiIndex.from_frame(table[['seed', 'cycle']])
    table['rrr'] = table['accuracy'] / clean.reindex(keys).to_numpy() if len(clean) else np.nan
    return table


# One metric as a table: rows = condition, columns = cycle; mean over the seeds
def cycle_table(table, metric):
    return table.pivot_table(index=['noise', 'level'], columns='cycle', values=metric, aggfunc='mean', sort=False)


# {condition: {cycle: correct per image, averaged over the seeds}} (images in order)
def _correct_per_image(predictions, steps):
    correct = {}
    for p in predictions.values():
        for condition, d in p.groupby(['noise', 'level'], sort=False):
            d = d.sort_values('image')
            for cycle in range(steps + 1):
                values = (d[f'pred_c{cycle}'] == d['label']).to_numpy(dtype=float)
                correct.setdefault(condition, {}).setdefault(cycle, []).append(values)
    return {c: {k: np.mean(v, axis=0) for k, v in cycles.items()} for c, cycles in correct.items()}


# What the cycles do under each noise, per condition (PCCNN: mean over its seeds):
# - accuracy after one pass (cycle 0) and after the last cycle
# - RRR (noisy / clean accuracy) after one pass and after the last cycle (the StandardCNN's RRR is in the figure)
# - robustness gain from the cycles = RRR after the last cycle - RRR after one pass: > 0 means the cycles add more (relative to the clean
#   images) under this noise, so they make the network more robust; < 0 less robust
# - bootstrap 95% CI of the robustness gain: the 10,000 images resampled with replacement (clean and noisy together, the
#   same resamples for every condition). Clean row: RRR = clean / clean = 1, so the gain and its CI are 0.
def cycle_effect(predictions, accuracy_table, steps=7, n_boot=2000, confidence=0.95, seed=0, chunk=200):
    alpha = (1 - confidence) / 2
    correct = _correct_per_image(predictions, steps)
    clean = correct[('clean', 0.0)]
    by_cycle = accuracy_table.set_index(['noise', 'level', 'seed']).sort_index()
    first, last = by_cycle[by_cycle['cycle'] == 0], by_cycle[by_cycle['cycle'] == steps]
    one_pass, after = 'one pass (cycle 0)', f'after {steps} cycles'
    rows = []
    for condition in correct:
        noise, level = condition
        row = {'noise': noise, 'level': level, f'PCCNN acc {one_pass}': first.loc[condition, 'accuracy'].mean(),
               f'PCCNN acc {after}': last.loc[condition, 'accuracy'].mean()}
        noisy = correct[condition]
        rng = np.random.default_rng(seed)
        boot = []
        for start in range(0, n_boot, chunk):
            index = rng.integers(0, len(noisy[0]), size=(min(chunk, n_boot - start), len(noisy[0])))
            rrr_last = noisy[steps][index].mean(axis=1) / clean[steps][index].mean(axis=1)
            rrr_first = noisy[0][index].mean(axis=1) / clean[0][index].mean(axis=1)
            boot.append(rrr_last - rrr_first)
        boot = np.concatenate(boot)
        rrr_first, rrr_last = first.loc[condition, 'rrr'].mean(), last.loc[condition, 'rrr'].mean()
        row.update({f'PCCNN RRR {one_pass}': rrr_first,
                    f'PCCNN RRR {after}': rrr_last, 'robustness gain from the cycles': rrr_last - rrr_first,
                    'CI low': np.quantile(boot, alpha), 'CI high': np.quantile(boot, 1 - alpha)})
        rows.append(row)
    return pd.DataFrame(rows).set_index(['noise', 'level'])


# RRR after every cycle, one panel per condition: one solid line per PCCNN seed (in the seed's colour) and the
# StandardCNN's RRR of the same seed as a dashed line in the same colour (paired by seed, no mean or SD). Where a solid
# line ends above its dashed line, that PCCNN keeps more of its clean accuracy than the StandardCNN of the same seed.
def plot_rrr_by_cycle(table, reference, levels=NOISE_LEVELS, steps=7, title=None, save=None):
    noises = list(NOISE_IDS)
    seeds = list(dict.fromkeys(table['seed']))
    fig, axes = plt.subplots(len(noises), len(levels), figsize=(3.6 * len(levels), 3.4 * len(noises)),
                             layout='constrained', squeeze=False)
    for row, noise in enumerate(noises):
        for column, level in enumerate(levels):
            ax = axes[row, column]
            subset = table[(table['noise'] == noise) & np.isclose(table['level'], level)]
            ref = reference[(reference['noise'] == noise) & np.isclose(reference['level'], level)].set_index('seed')['rrr']
            for k, seed in enumerate(seeds):
                color = SEED_COLORS.get(seed, list(SEED_COLORS.values())[k % len(SEED_COLORS)])
                marker = SEED_MARKERS.get(seed, list(SEED_MARKERS.values())[k % len(SEED_MARKERS)])
                curve = subset[subset['seed'] == seed].set_index('cycle')['rrr'].sort_index()
                ax.plot(curve.index, curve, color=color, marker=marker, markersize=4.5, linewidth=2)
                if seed in ref.index:
                    ax.axhline(ref[seed], color=color, linestyle='--', linewidth=1.4)
            ax.set_title(f"{NOISE_LABELS[noise].split(' (')[0]} {level:g}")
            ax.set_xticks(range(steps + 1))
            style_axis(ax)
        axes[row, 0].set_ylabel('RRR (noisy / clean accuracy)')
    for ax in axes[-1]:
        ax.set_xlabel('Cycle (0 = one pass)')
    handles = [Line2D([], [], color=SEED_COLORS.get(seed, '#555555'), marker=SEED_MARKERS.get(seed, 'o'), linewidth=2,
                      label=f'seed {seed}') for seed in seeds]
    handles += [Line2D([], [], color='#555555', linewidth=2, label='PCCNN after each cycle'),
                Line2D([], [], color='#555555', linestyle='--', linewidth=1.4, label='StandardCNN (same seed)')]
    fig.legend(handles=handles, frameon=False, loc='outside lower center', ncols=len(handles))
    if title:
        fig.suptitle(title, fontsize=13)
    save_figure(fig, save)
    plt.show()


# Per layer l: squared prediction error ||r_l-1 - W_l^T r_l||^2 and ||r_l-1||^2 (summed over the batch) after every
# cycle 0..steps, in ONE run of the cycles: the same steps as PCCNN.cycles, measured after each cycle. Gives the same
# numbers as model.prediction_errors(images, k) for every k, which reruns the cycles from the image for each k.
@torch.no_grad()
def _errors_every_cycle(model, images, steps):
    model.check_eval('prediction errors')
    masks = model.draw_dropout_masks(images)  # None in eval
    r, winners = model.first_pass(images, masks)  # cycle 0
    top = len(model.conv_layers)
    p = [None] * top

    def measure():
        errors, norms = [], []
        for l, layer in enumerate(model.conv_layers, start=1):
            prediction = layer.predict_down(r[l], winners[l], r[l - 1].shape[-2:])
            errors.append((r[l - 1] - prediction).pow(2).sum().item())
            norms.append(r[l - 1].pow(2).sum().item())
        return errors, norms

    measured = [measure()]
    for _ in range(steps):
        for l in range(top, 1, -1):
            p[l - 1] = model.layer(l).predict_down(r[l], winners[l], r[l - 1].shape[-2:])
            r[l - 1] = model.top_down_update(l - 1, r[l - 1], p[l - 1], masks[l - 1])
        p[0] = model.layer(1).predict_down(r[1], winners[1], images.shape[-2:])
        for l in range(1, top + 1):
            error = model.bottom_up_error(l, r[l - 1] - p[l - 1], winners[l])
            r[l] = model.bottom_up_update(l, r[l], error, masks[l])
        measured.append(measure())
    return measured


# Squared prediction error and ||r_l-1||^2 per layer after every cycle 0..steps (summed over the images), per seed and
# condition
@torch.no_grad()
def prediction_errors_by_cycle(models, images, device, conditions, steps=7, batch_size=64):
    layers = len(next(iter(models.values())).conv_layers)
    rows = []
    for noise, level in tqdm(conditions, desc='Conditions'):
        sums = {name: np.zeros((steps + 1, layers, 2)) for name in models}
        for start in range(0, len(images), batch_size):
            x = make_batch(images[start:start + batch_size], start, noise, level).to(device)
            for name, model in models.items():
                for cycle, (errors, norms) in enumerate(_errors_every_cycle(model, x, steps)):
                    sums[name][cycle, :, 0] += errors
                    sums[name][cycle, :, 1] += norms
        for name, values in sums.items():
            for cycle in range(steps + 1):
                for l in range(layers):
                    rows.append({'seed': name, 'noise': noise, 'level': level, 'cycle': cycle, 'layer': l + 1,
                                 'error': values[cycle, l, 0], 'norm': values[cycle, l, 1]})
    return pd.DataFrame(rows)


# Total prediction error (all layers) after every cycle as % of its value after cycle 0, per seed and condition
def error_left(errors):
    total = errors.groupby(['seed', 'noise', 'level', 'cycle'], sort=False)['error'].sum().reset_index()
    first = total[total['cycle'] == 0].set_index(['seed', 'noise', 'level'])['error']
    keys = pd.MultiIndex.from_frame(total[['seed', 'noise', 'level']])
    total['% left'] = 100 * total['error'] / first.reindex(keys).to_numpy()
    return total


# Relative prediction error per layer sqrt(error / ||r_l-1||^2) after one cycle count: rows = condition, columns = layer,
# mean over the seeds. 0 = perfect prediction, 1 = no better than predicting all zeros
def relative_errors(errors, cycle):
    subset = errors[errors['cycle'] == cycle].copy()
    subset['relative error'] = np.sqrt(subset['error'] / subset['norm'])
    return subset.pivot_table(index=['noise', 'level'], columns='layer', values='relative error', aggfunc='mean',
                              sort=False)


# Learned rates per seed and layer, as used in the cycles (ReLU, >= 0): top-down b (r1..r7) and bottom-up a (r1..r8),
# mean, min and max over the channels, and lambda (top eigenvalue of W^T W)
def learned_rates(models):
    rows = []
    for seed, model in models.items():
        layers = len(model.conv_layers)
        for l in range(1, layers + 1):
            a = torch.relu(model.bottom_up_rates[l - 1].detach()).flatten().cpu()
            row = {'seed': seed, 'layer': f'r{l}', 'b mean': np.nan, 'b min': np.nan, 'b max': np.nan,
                   'a mean': a.mean().item(), 'a min': a.min().item(), 'a max': a.max().item(),
                   'lambda': model.top_down_curvature[l - 1].item()}
            if l < layers:
                b = torch.relu(model.top_down_rates[l - 1].detach()).flatten().cpu()
                row.update({'b mean': b.mean().item(), 'b min': b.min().item(), 'b max': b.max().item()})
            rows.append(row)
    return pd.DataFrame(rows)


# What weight decay alone does to a parameter that gets no gradient from the loss: the training optimizer (SGD,
# Nesterov, momentum 0.9, weight decay 1e-4 on every parameter) and cosine schedule per step. Returns value / start.
def weight_decay_only_factor(steps, lr=0.05, min_lr=1e-5, momentum=0.9, weight_decay=1e-4):
    parameter = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.SGD([parameter], lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=min_lr)
    for _ in range(steps):
        parameter.grad = torch.zeros_like(parameter)
        optimizer.step()
        scheduler.step()
    return parameter.item()


# Rates of some layers set to 0 at test, restored afterwards (only in memory; the checkpoints are not changed).
# top_down = layers l whose b_l is 0 (r_l no longer moves toward the prediction from above),
# bottom_up = layers l whose a_l is 0 (r_l no longer corrected by the error from below).
@contextmanager
def rates_switched_off(model, top_down=(), bottom_up=()):
    parameters = [model.top_down_rates[l - 1] for l in top_down] + [model.bottom_up_rates[l - 1] for l in bottom_up]
    saved = [p.detach().clone() for p in parameters]
    try:
        with torch.no_grad():
            for p in parameters:
                p.zero_()
        yield model
    finally:
        with torch.no_grad():
            for p, value in zip(parameters, saved):
                p.copy_(value)


# Accuracy after every cycle with parts of the cycles switched off: {name: dict(top_down=..., bottom_up=...)}
def knockout_accuracy(models, images, labels, device, conditions, knockouts, steps=7, batch_size=64):
    tables = []
    for name, switched_off in knockouts.items():
        with ExitStack() as stack:
            for model in models.values():
                stack.enter_context(rates_switched_off(model, **switched_off))
            predictions = predictions_by_cycle(models, images, labels, device, conditions, steps, batch_size)
        tables.append(accuracy_by_cycle(predictions, steps).assign(knockout=name))
    return pd.concat(tables, ignore_index=True)

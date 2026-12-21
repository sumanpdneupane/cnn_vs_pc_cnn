import base64
import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import nbformat
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from src.utils.evaluation import METRIC_LABELS, MODEL_COLORS, NOISE_IDS, NOISE_LABELS, save_figure


def style_axis(ax):
    ax.grid(color='#e6e6e6', linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


# Read a notebook without the nbformat warning about cells without an id (older notebooks; the file is not changed)
def _read_notebook(path):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return nbformat.read(path, as_version=4)


# Every image output of a notebook saved as PNG: <prefix>_<section number>_<section title>_<k>.png
def save_notebook_images(notebook_path, out_dir, prefix):
    out_dir.mkdir(parents=True, exist_ok=True)
    section, counts, saved = 'start', {}, []
    for cell in _read_notebook(notebook_path).cells:
        if cell.cell_type == 'markdown':
            headings = [line for line in cell.source.splitlines() if line.startswith('## ')]
            if headings:
                text = headings[0].lstrip('# ')
                number = re.match(r'(\d+)', text)
                title = re.sub(r'[^a-z0-9]+', '_', re.sub(r'^\d+\s*·?\s*', '', text).lower()).strip('_')[:40]
                section = f'{int(number.group(1)):02d}_{title}' if number else title
            continue
        for output in cell.get('outputs', []):
            if 'image/png' in output.get('data', {}):
                counts[section] = counts.get(section, 0) + 1
                path = out_dir / f'{prefix}_{section}_{counts[section]}.png'
                path.write_bytes(base64.b64decode(output['data']['image/png']))
                saved.append(path)
    return saved


# The image output of the first code cell whose source contains `code` (e.g. a figure made in a training notebook)
def save_cell_image(notebook_path, code, out_path):
    for cell in _read_notebook(notebook_path).cells:
        if cell.cell_type == 'code' and code in cell.source:
            for output in cell.get('outputs', []):
                if 'image/png' in output.get('data', {}):
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    out_path.write_bytes(base64.b64decode(output['data']['image/png']))
                    return out_path
    raise ValueError(f'No image output of a cell with {code!r} in {notebook_path}')


# Training curves from metrics.csv. Loss = the training loss (cross-entropy with label smoothing 0.1; training: on
# the mixed labels). Clean training = the training images without augmentation, measured at epoch 1 and every 5 epochs.
TRAINING_PANELS = (('Acc', 'Accuracy (%)'), ('Loss', 'Loss'))
TRAINING_SPLITS = (('Train', '--', None, 'training (augmented)'), ('Val', '-', None, 'validation'),
                   ('Clean Train', ':', 'o', 'clean training'))


# Every model in one panel per metric: mean of the seeds (line) and ± 1 SD (band)
def plot_training_curves(runs, title=None, save=None):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.3), layout='constrained')
    for name, paths in runs.items():
        tables = [pd.read_csv(path).set_index('Epoch') for path in paths]
        color = MODEL_COLORS.get(name, '#555555')
        seeds = f'{len(tables)} seeds' if len(tables) > 1 else '1 seed'
        for ax, (metric, _) in zip(axes, TRAINING_PANELS):
            for split, line_style, marker, label in TRAINING_SPLITS:
                table = pd.concat([t[f'{split} {metric}'] for t in tables], axis=1).dropna(how='all')
                mean = table.mean(axis=1)
                if table.shape[1] > 1:
                    sd = table.std(axis=1, ddof=1)
                    ax.fill_between(mean.index, mean - sd, mean + sd, color=color, alpha=0.15, linewidth=0)
                ax.plot(mean.index, mean, color=color, linestyle=line_style, marker=marker, markersize=3,
                        linewidth=1.8, label=f'{name} ({seeds}), {label}')
    for ax, (_, ylabel) in zip(axes, TRAINING_PANELS):
        ax.set_xlabel('Epoch')
        ax.set_ylabel(ylabel)
        style_axis(ax)
    axes[0].set_ylim(bottom=0)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc='outside lower center', ncols=len(runs))
    if title:
        fig.suptitle(title, fontsize=13)
    save_figure(fig, save)
    plt.show()


# Fixed colour and marker per seed in the per-seed figures: the same seed looks the same in every figure. Green,
# orange and sky blue: other shades than the model colours (dark blue, orange-red) and colour-blind safe (OKLab distance
# >= 14 between any two under protanopia, deuteranopia and tritanopia); the markers tell them apart without colour too.
SEED_COLORS = {42: '#2E8B57', 21: '#E69F00', 84: '#56B4E9'}
SEED_MARKERS = {42: 'o', 21: 's', 84: '^'}


# Every seed: one column per model (rows = accuracy, loss; the same y-axis in a row), one line per seed and split.
# Seeds in their own colours (SEED_COLORS); the line style shows the split (training, validation, clean training).
def plot_training_curves_seeds(runs, title=None, save=None):
    fig, axes = plt.subplots(2, len(runs), figsize=(5 * len(runs), 8.5), sharex=True, sharey='row',
                             layout='constrained', squeeze=False)
    for column, (name, paths) in enumerate(runs.items()):
        seed_handles = []
        for k, path in enumerate(paths):
            table = pd.read_csv(path).set_index('Epoch')
            found = re.search(r'seed(\d+)', str(path))
            seed = int(found.group(1)) if found else None
            seed_color = SEED_COLORS.get(seed, list(SEED_COLORS.values())[k % len(SEED_COLORS)])
            seed_handles.append(Line2D([], [], color=seed_color, linewidth=2,
                                       label=f'seed {seed}' if found else Path(path).parent.name))
            for row, (metric, _) in enumerate(TRAINING_PANELS):
                for split, line_style, marker, _ in TRAINING_SPLITS:
                    curve = table[f'{split} {metric}'].dropna()  # clean training: measured epochs only
                    axes[row, column].plot(curve.index, curve, color=seed_color, linestyle=line_style,
                                           marker=marker, markersize=3, linewidth=1.5)
        axes[0, column].set_title(name)
        axes[0, column].legend(handles=seed_handles, frameon=False, loc='lower right')
        axes[1, column].set_xlabel('Epoch')
    for row, (_, ylabel) in enumerate(TRAINING_PANELS):
        axes[row, 0].set_ylabel(ylabel)
        for ax in axes[row]:
            ax.tick_params(axis='y', labelleft=True)
            style_axis(ax)
    axes[0, 0].set_ylim(bottom=0)
    styles = [Line2D([], [], color='#555555', linestyle=line_style, marker=marker, markersize=3, linewidth=1.5,
                     label=label) for _, line_style, marker, label in TRAINING_SPLITS]
    fig.legend(handles=styles, frameon=False, loc='outside lower center', ncols=len(styles))
    if title:
        fig.suptitle(title, fontsize=13)
    save_figure(fig, save)
    plt.show()


# One metric against the noise level for every seed of one model: one line per seed (no mean or SD), one panel per
# noise type, clean at the left. summaries: {seed: robustness_summary}
def plot_metric_per_seed(summaries, metric, model_name, title=None, save=None):
    fig, axes = plt.subplots(1, len(NOISE_IDS), figsize=(11, 3.8), layout='constrained', sharey=True)
    for k, (seed, summary) in enumerate(summaries.items()):
        values = summary.set_index(['noise', 'level'])[metric]
        clean = values.loc[('clean', 0.0)]
        color = SEED_COLORS.get(seed, list(SEED_COLORS.values())[k % len(SEED_COLORS)])
        marker = SEED_MARKERS.get(seed, list(SEED_MARKERS.values())[k % len(SEED_MARKERS)])
        for ax, noise in zip(axes, NOISE_IDS):
            noisy = values.loc[noise]
            x = np.r_[0.0, noisy.index.to_numpy(dtype=float)]
            ax.plot(x, np.r_[clean, noisy.to_numpy()], color=color, marker=marker, markersize=6, linewidth=2.2,
                    label=f'seed {seed}')
            ax.set_xticks(x, ['clean'] + [f'{level:g}' for level in x[1:]])
    for ax, noise in zip(axes, NOISE_IDS):
        ax.set_xlabel(NOISE_LABELS[noise])
        ax.tick_params(axis='y', labelleft=True)
        style_axis(ax)
    axes[0].set_ylabel(METRIC_LABELS.get(metric, metric))
    axes[0].legend(frameon=False)
    fig.suptitle(title or f'{model_name}: {METRIC_LABELS.get(metric, metric)} of every seed', fontsize=12)
    save_figure(fig, save)
    plt.show()


# Accuracy difference B - A per noise level with its bootstrap 95% CI (error bars); 0 = no difference
def plot_accuracy_difference(bootstrap, name_a, name_b, title=None, save=None):
    fig, axes = plt.subplots(1, len(NOISE_IDS), figsize=(11, 3.8), layout='constrained', sharey=True)
    color = MODEL_COLORS.get(name_b, '#555555')
    clean = bootstrap.loc[('clean', 0.0)]
    for ax, noise in zip(axes, NOISE_IDS):
        noisy = bootstrap.loc[noise]
        x = np.r_[0.0, noisy.index.to_numpy(dtype=float)]
        difference = np.r_[clean['difference'], noisy['difference']]
        low, high = np.r_[clean['ci low'], noisy['ci low']], np.r_[clean['ci high'], noisy['ci high']]
        ax.axhline(0, color='#7f7f7f', linewidth=1)
        ax.errorbar(x, difference, yerr=[difference - low, high - difference], color=color, linewidth=2,
                    marker='o', markersize=6, capsize=4)
        ax.set_xticks(x, ['clean'] + [f'{level:g}' for level in x[1:]])
        ax.set_xlabel(NOISE_LABELS[noise])
        ax.tick_params(axis='y', labelleft=True)
        style_axis(ax)
    axes[0].set_ylabel(f'{name_b} − {name_a}\naccuracy (pp)')
    fig.suptitle(title or f'Accuracy difference {name_b} − {name_a} (bootstrap 95% CI)', fontsize=13)
    save_figure(fig, save)
    plt.show()


COST_LABELS = {'inference FLOPs': 'Inference FLOPs', 'inference per image (ms)': 'Inference time',
               'training FLOPs': 'Training FLOPs', 'training step (ms)': 'Training step time',
               'training memory (MB)': 'Training GPU memory', 'hours per run': 'Training time per run'}


# Compute cost of the other models as times StandardCNN (horizontal bars; dashed line = StandardCNN = 1)
def plot_compute_cost(ratios, title=None, save=None):
    columns = [c for c in COST_LABELS if c in ratios.columns]
    models = [m for m in ratios.index if m != 'StandardCNN']
    fig, ax = plt.subplots(figsize=(9, 0.75 * len(columns) * len(models) / 2 + 1.5), layout='constrained')
    height = 0.8 / len(models)
    y = np.arange(len(columns))
    for k, name in enumerate(models):
        values = ratios.loc[name, columns].to_numpy(dtype=float)
        positions = y - 0.4 + height * (k + 0.5)
        ax.barh(positions, values, height=height * 0.9, color=MODEL_COLORS.get(name, '#555555'), label=name)
        for position, value in zip(positions, values):
            ax.text(value, position, f' {value:.1f}', va='center', fontsize=9, color='#1f1f1f')
    ax.axvline(1, color='#7f7f7f', linewidth=1, linestyle='--', label='StandardCNN (= 1)')
    ax.set_yticks(y, [COST_LABELS[c] for c in columns])
    ax.invert_yaxis()
    ax.set_xlabel('Times StandardCNN')
    ax.set_xlim(0, np.nanmax(ratios.loc[models, columns].to_numpy(dtype=float)) * 1.12)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc='outside lower center', ncols=len(models) + 1)
    style_axis(ax)
    ax.grid(axis='y', visible=False)
    if title:
        ax.set_title(title)
    save_figure(fig, save)
    plt.show()

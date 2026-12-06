import base64
import re
from pathlib import Path

import matplotlib.pyplot as plt
import nbformat
import numpy as np
import pandas as pd

from src.utils.evaluation import MODEL_COLORS, NOISE_IDS, NOISE_LABELS, save_figure


def style_axis(ax):
    ax.grid(color='#e6e6e6', linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


# Every image output of a notebook saved as PNG: <prefix>_<section number>_<section title>_<k>.png
def save_notebook_images(notebook_path, out_dir, prefix):
    out_dir.mkdir(parents=True, exist_ok=True)
    section, counts, saved = 'start', {}, []
    for cell in nbformat.read(notebook_path, as_version=4).cells:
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


# Validation accuracy per epoch from metrics.csv: mean of the seeds (line) and ± 1 SD (band) for every model
def plot_training_curves(runs, title=None, save=None):
    fig, ax = plt.subplots(figsize=(8, 4.5), layout='constrained')
    for name, paths in runs.items():
        table = pd.concat([pd.read_csv(path).set_index('Epoch')['Val Acc'] for path in paths], axis=1)
        mean = table.mean(axis=1)
        color = MODEL_COLORS.get(name, '#555555')
        if table.shape[1] > 1:
            sd = table.std(axis=1, ddof=1)
            ax.fill_between(mean.index, mean - sd, mean + sd, color=color, alpha=0.2, linewidth=0)
        seeds = f'{table.shape[1]} seeds' if table.shape[1] > 1 else '1 seed'
        ax.plot(mean.index, mean, color=color, linewidth=2, label=f'{name} ({seeds})')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Validation accuracy (%)')
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc='lower right')
    style_axis(ax)
    if title:
        ax.set_title(title)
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

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib.colors import PowerNorm
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm.auto import tqdm

from src.dataset.noise_and_augumentation import GaussianNoise, SaltPepperNoise
from src.dataset.tiny_imagenet_dataset import TinyImageNetDataset
from src.utils.utils import means, stds

# Noise levels from the proposal: Gaussian std and salt-and-pepper fraction of pixels, pixel range [0, 1]
NOISE_LEVELS = (0.05, 0.1, 0.2, 0.3, 0.5)
NOISE_IDS = {'gaussian': 1, 'salt_pepper': 2}


# Save a figure as PNG (200 dpi) when a path is given, e.g. for the report and README
def save_figure(fig, path):
    if path is not None:
        fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')


# Clean first, then Gaussian and salt-and-pepper at every level
def noise_conditions(levels=NOISE_LEVELS):
    return [('clean', 0.0)] + [(noise, level) for noise in NOISE_IDS for level in levels]


def make_noise(noise, level):
    if noise == 'clean':
        return None
    if noise == 'gaussian':
        return GaussianNoise(sigma=level)
    if noise == 'salt_pepper':
        return SaltPepperNoise(noise_level=level)
    raise ValueError(f'Unknown noise {noise!r}')


# Fixed seed per (noise, level, image): every model and every notebook gets exactly the same noisy images
def noise_seed(noise, level, index):
    return NOISE_IDS[noise] * 10 ** 8 + round(level * 1000) * 10 ** 5 + index


# All validation images (val folder order) as uint8 (N, 3, 64, 64) and their labels.
# ToTensor = uint8 / 255, so images.float() / 255 are exactly the images the models were validated on.
def load_val_images(tiny_root, batch_size=500):
    dataset = TinyImageNetDataset(root=tiny_root, split='val', transform=transforms.PILToTensor())
    images, labels = [], []
    for x, y in tqdm(DataLoader(dataset, batch_size=batch_size, shuffle=False), desc='Loading val images'):
        images.append(x)
        labels.append(y)
    return dataset, torch.cat(images), torch.cat(labels)


# images[start:start + n] in [0, 1] with noise from the project noise classes (clipped to [0, 1])
def noisy_images(images, start, noise='clean', level=0.0):
    x = images.float().div(255)
    noise_fn = make_noise(noise, level)
    if noise_fn is not None:
        cpu_rng = torch.random.default_generator  # the noise classes draw from the global CPU generator
        for j in range(x.size(0)):
            cpu_rng.manual_seed(noise_seed(noise, level, start + j))
            x[j] = noise_fn(x[j])
    return x


# Noisy images normalised as in training (noise is added before normalisation)
def make_batch(images, start, noise='clean', level=0.0):
    mean = torch.tensor(means).view(1, 3, 1, 1)
    std = torch.tensor(stds).view(1, 3, 1, 1)
    return (noisy_images(images, start, noise, level) - mean) / std


# Several images (one figure each) at every noise level
def show_noise_examples(images, labels, class_names, indices=(0, 7201, 9801), levels=NOISE_LEVELS):
    for index in indices:
        show_noise_example(images, labels, class_names, index, levels)


# One image at every noise level: row 1 Gaussian (std), row 2 salt-and-pepper (fraction of pixels)
def show_noise_example(images, labels, class_names, index=0, levels=NOISE_LEVELS, save=None):
    columns = (0.0,) + tuple(levels)
    row_names = {'gaussian': 'Gaussian\n(std)', 'salt_pepper': 'Salt-and-pepper\n(fraction of pixels)'}
    fig, axes = plt.subplots(len(NOISE_IDS), len(columns), figsize=(2.2 * len(columns), 2.8 * len(NOISE_IDS)),
                             layout='constrained')
    for row, noise in enumerate(NOISE_IDS):
        for col, level in enumerate(columns):
            x = noisy_images(images[index:index + 1], index, noise if level > 0 else 'clean', level)[0]
            ax = axes[row, col]
            ax.imshow(x.permute(1, 2, 0).numpy(), interpolation='nearest')
            ax.set_title('clean' if level == 0 else f'{level}', fontsize=11)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        axes[row, 0].set_ylabel(row_names[noise], fontsize=11)
    fig.suptitle(f'Image {index}: {class_names[int(labels[index])]}', fontsize=13)
    save_figure(fig, save)
    plt.show()


# Per-image predictions of every model on every condition; the same noisy batch goes to every model.
# models: {name: model}. Returns {name: DataFrame(noise, level, image, label, pred, confidence, loss, loss_ls)}.
# loss = cross-entropy; loss_ls = cross-entropy with the training label smoothing (to check against metrics.csv).
@torch.inference_mode()
def evaluate(models, images, labels, device, conditions=None, batch_size=64, label_smoothing=0.1):
    for model in models.values():
        model.eval()
    parts = {name: [] for name in models}
    for noise, level in tqdm(conditions, desc='Conditions'):
        outputs = {name: [] for name in models}
        for start in range(0, len(images), batch_size):
            x = make_batch(images[start:start + batch_size], start, noise, level).to(device)
            y = labels[start:start + batch_size].to(device)
            for name, model in models.items():
                log_probs = F.log_softmax(model(x).float(), dim=1)
                loss = -log_probs.gather(1, y[:, None]).squeeze(1)
                loss_ls = (1 - label_smoothing) * loss - label_smoothing * log_probs.mean(dim=1)
                top_log_prob, pred = log_probs.max(dim=1)
                outputs[name].append(torch.stack([pred.float(), top_log_prob.exp(), loss, loss_ls], dim=1).cpu())
        for name, chunks in outputs.items():
            values = torch.cat(chunks).numpy()
            parts[name].append(pd.DataFrame({'noise': noise, 'level': level, 'image': np.arange(len(images)),
                                             'label': labels.numpy(), 'pred': values[:, 0].astype(int),
                                             'confidence': values[:, 1], 'loss': values[:, 2],
                                             'loss_ls': values[:, 3]}))
    return {name: pd.concat(frames, ignore_index=True) for name, frames in parts.items()}


# Expected calibration error in % (Guo et al., 2017): equal-width confidence bins (lower, upper]
def expected_calibration_error(confidence, correct, n_bins=15):
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=float)
    bins = np.clip(np.ceil(confidence * n_bins).astype(int) - 1, 0, n_bins - 1)
    confidence_sum = np.bincount(bins, weights=confidence, minlength=n_bins)
    correct_sum = np.bincount(bins, weights=correct, minlength=n_bins)
    return 100 * np.abs(correct_sum - confidence_sum).sum() / len(confidence)


# Per condition: accuracy, accuracy drop, RRR = noisy / clean accuracy, loss, loss increase and ECE
def robustness_summary(predictions, n_bins=15):
    rows = []
    for (noise, level), d in predictions.groupby(['noise', 'level'], sort=False):
        correct = (d['pred'] == d['label']).to_numpy()
        rows.append({'noise': noise, 'level': level, 'accuracy': 100 * correct.mean(), 'loss': d['loss'].mean(),
                     'ece': expected_calibration_error(d['confidence'], correct, n_bins),
                     'loss_ls': d['loss_ls'].mean()})
    summary = pd.DataFrame(rows)
    clean = summary[summary['noise'] == 'clean'].iloc[0]
    summary['accuracy_drop'] = clean['accuracy'] - summary['accuracy']
    summary['rrr'] = summary['accuracy'] / clean['accuracy']
    summary['loss_increase'] = summary['loss'] - clean['loss']
    return summary[['noise', 'level', 'accuracy', 'accuracy_drop', 'rrr', 'loss', 'loss_increase', 'ece', 'loss_ls']]


# Clean accuracy, loss and macro precision / recall / F1 in %
def clean_metrics(predictions):
    d = predictions[predictions['noise'] == 'clean']
    precision, recall, f1, _ = precision_recall_fscore_support(d['label'], d['pred'], average='macro',
                                                               zero_division=0)
    return {'accuracy': 100 * (d['pred'] == d['label']).mean(), 'loss': d['loss'].mean(),
            'precision': 100 * precision, 'recall': 100 * recall, 'f1': 100 * f1}


# Confusion matrix (rows = true class, columns = predicted class) for one condition, clean by default
def confusion_matrix_of(predictions, num_classes, noise='clean', level=0.0):
    d = predictions[(predictions['noise'] == noise) & (predictions['level'] == level)]
    return confusion_matrix(d['label'], d['pred'], labels=np.arange(num_classes))


# One panel per matrix; each row is divided by its true-class count, so the diagonal is the per-class accuracy.
# A square-root-like colour scale (gamma 0.4) keeps the small off-diagonal confusions visible.
def plot_confusion_matrices(matrices, titles, gamma=0.4, save=None):
    fig, axes = plt.subplots(1, len(matrices), figsize=(5 * len(matrices), 5.2), layout='constrained', squeeze=False)
    for ax, matrix, title in zip(axes[0], matrices, titles):
        rates = matrix / matrix.sum(axis=1, keepdims=True)
        image = ax.imshow(rates, cmap='Blues', norm=PowerNorm(gamma=gamma, vmin=0, vmax=1), interpolation='nearest')
        ticks = [0, 50, 100, 150, len(matrix) - 1]
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_title(title)
        ax.set_xlabel('Predicted class')
        ax.set_ylabel('True class')
    fig.colorbar(image, ax=axes[0], shrink=0.85, label='Fraction of the true class')
    save_figure(fig, save)
    plt.show()


# Most frequent (true class -> predicted class) mistakes, summed over the matrices (e.g. the seeds)
def top_confusions(matrices, class_names, k=15):
    total = sum(matrices.values())
    mistakes = total.copy()
    np.fill_diagonal(mistakes, 0)
    rows = []
    for flat in np.argsort(-mistakes, axis=None, kind='stable')[:k]:
        true, pred = divmod(int(flat), mistakes.shape[1])
        row = {'true class': class_names[true], 'predicted as': class_names[pred]}
        row.update({name: int(matrix[true, pred]) for name, matrix in matrices.items()})
        row['total'] = int(mistakes[true, pred])
        row['% of true class'] = 100 * mistakes[true, pred] / total[true].sum()
        rows.append(row)
    return pd.DataFrame(rows)


# Classes of the most frequent mistakes (either direction), in groups of classes that are confused with each other
def most_confused_groups(matrix, max_classes=20):
    mistakes = matrix.copy()
    np.fill_diagonal(mistakes, 0)
    pair_counts = np.triu(mistakes + mistakes.T, k=1)
    chosen, parent = [], {}

    def root(c):
        while parent[c] != c:
            c = parent[c]
        return c

    for flat in np.argsort(-pair_counts, axis=None, kind='stable'):
        if len(chosen) >= max_classes or pair_counts.flat[flat] == 0:
            break
        a, b = divmod(int(flat), pair_counts.shape[1])
        new = [c for c in (a, b) if c not in parent]
        if len(chosen) + len(new) > max_classes:
            continue
        for c in new:
            parent[c] = c
            chosen.append(c)
        parent[root(b)] = root(a)

    groups = {}
    for c in chosen:
        groups.setdefault(root(c), []).append(c)
    return list(groups.values())


# Labelled confusion matrix of a few classes, in % of each true class; lines separate the groups
def plot_confusion_subset(matrix, class_names, groups, title, gamma=0.5, save=None):
    classes = [c for group in groups for c in group]
    percent = 100 * matrix[np.ix_(classes, classes)] / matrix[classes].sum(axis=1, keepdims=True)
    n = len(classes)
    fig, ax = plt.subplots(figsize=(0.42 * n + 3.2, 0.42 * n + 2.2), layout='constrained')
    image = ax.imshow(percent, cmap='Blues', norm=PowerNorm(gamma=gamma, vmin=0, vmax=100))
    names = [class_names[c] for c in classes]
    ax.set_xticks(range(n), names, rotation=55, ha='right', rotation_mode='anchor', fontsize=9)
    ax.set_yticks(range(n), names, fontsize=9)
    for i in range(n):
        for j in range(n):
            if percent[i, j] >= 0.5:
                ax.text(j, i, f'{percent[i, j]:.0f}', ha='center', va='center', fontsize=7,
                        color='white' if percent[i, j] > 30 else '#1f1f1f')
    edge = -0.5
    for group in groups[:-1]:
        edge += len(group)
        ax.axhline(edge, color='#7f7f7f', linewidth=0.8)
        ax.axvline(edge, color='#7f7f7f', linewidth=0.8)
    ax.set_xlabel('Predicted class')
    ax.set_ylabel('True class')
    ax.set_title(title)
    fig.colorbar(image, ax=ax, shrink=0.8, label='% of the true class')
    save_figure(fig, save)
    plt.show()


# Per class of each group, in % of its images: correct, predicted as another class of the same group,
# predicted as any of the other classes; plus the group class it is most often confused with
def confused_groups_table(matrix, class_names, groups):
    rows = []
    for number, group in enumerate(groups, start=1):
        for c in group:
            n = matrix[c].sum()
            others = [g for g in group if g != c]
            main = max(others, key=lambda g: matrix[c, g])
            correct, in_group = 100 * matrix[c, c] / n, 100 * matrix[c, others].sum() / n
            rows.append({'group': number, 'class': class_names[c], 'correct %': correct,
                         'same group %': in_group, 'other classes %': 100 - correct - in_group,
                         'most confused with': f'{class_names[main]} ({100 * matrix[c, main] / n:.0f}%)'})
    return pd.DataFrame(rows)


# One metric per condition: a column per seed, then mean and SD over the seeds
def seed_table(summaries, metric):
    table = pd.concat({f'seed {seed}': s.set_index(['noise', 'level'])[metric] for seed, s in summaries.items()},
                      axis=1)
    mean, sd = table.mean(axis=1), table.std(axis=1, ddof=1)
    table['mean'], table['sd'] = mean, sd
    return table


# Fixed colour per model (Okabe-Ito, colour-blind safe): the colour follows the model in every figure
MODEL_COLORS = {'StandardCNN': '#0072B2', 'PCCNN': '#D55E00', 'PCCNNEP': '#009E73'}
METRIC_LABELS = {'accuracy': 'Accuracy (%)', 'accuracy_drop': 'Accuracy drop (pp)', 'rrr': 'RRR',
                 'loss': 'Loss (cross-entropy)', 'loss_increase': 'Loss increase', 'ece': 'ECE (%)'}
NOISE_LABELS = {'gaussian': 'Gaussian noise (std)', 'salt_pepper': 'Salt-and-pepper noise (fraction of pixels)'}


# Each metric against the noise level: one row per metric, one column per noise type.
# results: {model name: {seed: robustness_summary}}; line = mean over the seeds, band = ± 1 SD, clean at level 0.
def plot_robustness_curves(results, metrics=('accuracy', 'accuracy_drop', 'rrr', 'loss_increase', 'ece'),
                           title=None, save=None):
    fig, axes = plt.subplots(len(metrics), len(NOISE_IDS), figsize=(11, 3.2 * len(metrics)), layout='constrained',
                             squeeze=False, sharey='row')
    for name, summaries in results.items():
        color = MODEL_COLORS.get(name, '#555555')
        for row, metric in enumerate(metrics):
            table = seed_table(summaries, metric)
            clean = table.loc[('clean', 0.0)]
            for col, noise in enumerate(NOISE_IDS):
                noisy = table.loc[noise]
                x = np.r_[0.0, noisy.index.to_numpy(dtype=float)]
                mean, sd = np.r_[clean['mean'], noisy['mean']], np.r_[clean['sd'], noisy['sd']]
                ax = axes[row, col]
                ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.2, linewidth=0)
                ax.plot(x, mean, color=color, linewidth=2, marker='o', markersize=6, label=name)
                ax.set_xticks(x, ['clean'] + [f'{level:g}' for level in x[1:]])
    for row, metric in enumerate(metrics):
        for col, noise in enumerate(NOISE_IDS):
            ax = axes[row, col]
            ax.set_ylim(bottom=0)
            ax.set_xlabel(NOISE_LABELS[noise])
            ax.set_ylabel(METRIC_LABELS.get(metric, metric))
            ax.tick_params(axis='y', labelleft=True)
            ax.grid(color='#e6e6e6', linewidth=0.8)
            ax.set_axisbelow(True)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
    if len(results) > 1:
        axes[0, -1].legend(loc='best', frameon=False)
    if title:
        fig.suptitle(title, fontsize=13)
    save_figure(fig, save)
    plt.show()


METRIC_DIGITS = {'accuracy': 2, 'accuracy_drop': 2, 'rrr': 3, 'loss': 3, 'loss_increase': 3, 'ece': 2}


# Interactive version of plot_robustness_curves (Plotly): hover a point to see the mean ± SD and every seed's value
def plot_robustness_curves_interactive(results, metrics=('accuracy', 'accuracy_drop', 'rrr', 'loss_increase', 'ece'),
                                       title=None):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    noises = list(NOISE_IDS)
    fig = make_subplots(rows=len(metrics), cols=len(noises), shared_yaxes=True, horizontal_spacing=0.05,
                        vertical_spacing=0.05, column_titles=[NOISE_LABELS[noise] for noise in noises])
    for name, summaries in results.items():
        color = MODEL_COLORS.get(name, '#555555')
        band = 'rgba({}, {}, {}, 0.2)'.format(*(int(color[i:i + 2], 16) for i in (1, 3, 5)))
        for row, metric in enumerate(metrics, start=1):
            table = seed_table(summaries, metric)
            seed_columns = [c for c in table.columns if c.startswith('seed')]
            clean = table.loc[('clean', 0.0)]
            digits = METRIC_DIGITS.get(metric, 3)
            for col, noise in enumerate(noises, start=1):
                noisy = table.loc[noise]
                x = np.r_[0.0, noisy.index.to_numpy(dtype=float)]
                mean, sd = np.r_[clean['mean'], noisy['mean']], np.r_[clean['sd'], noisy['sd']]
                seeds = np.vstack([clean[seed_columns].to_numpy(dtype=float),
                                   noisy[seed_columns].to_numpy(dtype=float)])
                names = ['clean'] + [f'{NOISE_LABELS[noise].split(" noise")[0]} {level:g}' for level in x[1:]]
                if len(seed_columns) > 1:
                    text = [f'{label}<br>{METRIC_LABELS.get(metric, metric)}: {m:.{digits}f} ± {s:.{digits}f}<br>'
                            + '<br>'.join(f'{c}: {v:.{digits}f}' for c, v in zip(seed_columns, values))
                            for label, m, s, values in zip(names, mean, sd, seeds)]
                    fig.add_trace(go.Scatter(x=x, y=mean + sd, mode='lines', line=dict(width=0), hoverinfo='skip',
                                             showlegend=False, legendgroup=name), row=row, col=col)
                    fig.add_trace(go.Scatter(x=x, y=mean - sd, mode='lines', line=dict(width=0), fill='tonexty',
                                             fillcolor=band, hoverinfo='skip', showlegend=False, legendgroup=name),
                                  row=row, col=col)
                else:  # one seed: its value, no SD band
                    text = [f'{label}<br>{METRIC_LABELS.get(metric, metric)} ({seed_columns[0]}): {m:.{digits}f}'
                            for label, m in zip(names, mean)]
                fig.add_trace(go.Scatter(x=x, y=mean, mode='lines+markers', name=name, legendgroup=name,
                                         showlegend=row == 1 and col == 1, line=dict(color=color, width=2),
                                         marker=dict(size=8), text=text,
                                         hovertemplate=f'<b>{name}</b><br>%{{text}}<extra></extra>'),
                              row=row, col=col)
            fig.update_yaxes(title_text=METRIC_LABELS.get(metric, metric), row=row, col=1)
    levels = (0.0,) + tuple(NOISE_LEVELS)
    fig.update_xaxes(tickvals=levels, ticktext=['clean'] + [f'{level:g}' for level in levels[1:]],
                     range=[-0.02, max(levels) + 0.02], showgrid=True, gridcolor='#e6e6e6')
    fig.update_yaxes(rangemode='tozero', showgrid=True, gridcolor='#e6e6e6')
    fig.update_layout(template='plotly_white', height=250 * len(metrics) + 120, title=title,
                      showlegend=len(results) > 1, hovermode='closest', hoverlabel=dict(bgcolor='white'),
                      legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
                      margin=dict(l=70, r=30, t=110, b=50))
    fig.show()

import numpy as np
import pandas as pd
from scipy import stats

from src.utils.evaluation import NOISE_IDS, clean_metrics, robustness_summary, seed_table

# Folder of each model's noise-evaluation results: results/<folder>/predictions_seed<seed>.csv
MODEL_FOLDERS = {'StandardCNN': 'cnn', 'PCCNN': 'pc_cnn', 'PCCNNEP': 'pc_cnn_ep'}


# {seed: per-image predictions} of one model (written by its noise evaluation notebook)
def load_predictions(results_dir, folder, seeds):
    predictions = {}
    for seed in seeds:
        path = results_dir / folder / f'predictions_seed{seed}.csv'
        if not path.exists():
            raise FileNotFoundError(f'{path} not found: run the noise evaluation notebook of this model first.')
        predictions[seed] = pd.read_csv(path)
    return predictions


# {(noise, level): True / False per image, in image order} for one seed
def correct_by_condition(predictions):
    correct = {}
    for condition, d in predictions.groupby(['noise', 'level'], sort=False):
        d = d.sort_values('image')
        correct[condition] = d['pred'].to_numpy() == d['label'].to_numpy()
    return correct


# Holm-Bonferroni adjusted p-values (missing p-values stay missing)
def holm(p_values):
    p = pd.Series(p_values, dtype=float)
    valid = p.dropna().sort_values()
    adjusted = (valid * np.arange(len(valid), 0, -1)).cummax().clip(upper=1.0)
    return adjusted.reindex(p.index)


# Clean accuracy, loss, precision, recall and F1 of every model: mean and SD over its seeds
def clean_comparison(predictions):
    rows = {}
    for name, by_seed in predictions.items():
        table = pd.DataFrame([clean_metrics(p) for p in by_seed.values()]).astype(float)
        for metric in table.columns:
            rows.setdefault(name, {})[(metric, 'mean')] = table[metric].mean()
            rows[name][(metric, 'sd')] = table[metric].std(ddof=1) if len(table) > 1 else np.nan
    return pd.DataFrame(rows).T


# One metric per condition for every model: mean and SD over its seeds (SD only with more than one seed)
def side_by_side(summaries, metric):
    columns = {}
    for name, by_seed in summaries.items():
        table = seed_table(by_seed, metric)
        columns[(name, 'mean')] = table['mean']
        if len(by_seed) > 1:
            columns[(name, 'sd')] = table['sd']
    return pd.DataFrame(columns)


# Corruption error (Hendrycks and Dietterich, 2019) with a reference model (here StandardCNN, mean of its seeds):
#   CE per condition = error / reference error;  CE per noise type = sum of errors over the levels / same for the
#   reference;  relative CE = the same with the error increase over clean;  mCE = mean CE over the noise types.
# Computed per seed of the model, then mean and SD over its seeds. Errors in % (100 - accuracy).
def corruption_errors(summaries, reference):
    reference_error = 100 - seed_table(reference, 'accuracy')['mean']
    per_condition, per_noise = {}, {}
    for name, by_seed in summaries.items():
        table = seed_table(by_seed, 'accuracy')
        seed_columns = [c for c in table.columns if c.startswith('seed')]
        error = 100 - table[seed_columns]
        ce = error.div(reference_error, axis=0).drop(index='clean', level='noise')
        per_condition[(name, 'mean')] = ce.mean(axis=1)
        if len(seed_columns) > 1:
            per_condition[(name, 'sd')] = ce.std(axis=1, ddof=1)

        values = {}
        for noise in NOISE_IDS:
            noisy, ref_noisy = error.loc[noise], reference_error.loc[noise]
            clean, ref_clean = error.loc[('clean', 0.0)], reference_error.loc[('clean', 0.0)]
            values[f'CE {noise}'] = noisy.sum() / ref_noisy.sum()
            values[f'relative CE {noise}'] = (noisy - clean).sum() / (ref_noisy - ref_clean).sum()
        values = pd.DataFrame(values)  # one row per seed
        values['mCE'] = values[[f'CE {noise}' for noise in NOISE_IDS]].mean(axis=1)
        values['relative mCE'] = values[[f'relative CE {noise}' for noise in NOISE_IDS]].mean(axis=1)
        per_noise[name] = pd.concat({'mean': values.mean(), 'sd': values.std(ddof=1) if len(values) > 1 else
                                     values.mean() * np.nan}, axis=1).stack()
    return pd.DataFrame(per_condition), pd.DataFrame(per_noise).T


# Paired t-test over the seeds (seed s of A with seed s of B) for one metric, per condition: difference = B - A.
# Also the 95% confidence interval of the mean difference (t distribution, n - 1 = 2 degrees of freedom).
def paired_t_tests(summaries_a, summaries_b, metric='accuracy', confidence=0.95):
    a, b = seed_table(summaries_a, metric), seed_table(summaries_b, metric)
    seed_columns = [c for c in a.columns if c.startswith('seed')]
    assert seed_columns == [c for c in b.columns if c.startswith('seed')], 'the two models need the same seeds'
    rows = []
    for condition in a.index:
        x, y = a.loc[condition, seed_columns].to_numpy(float), b.loc[condition, seed_columns].to_numpy(float)
        row = {'A mean': x.mean(), 'B mean': y.mean(), 'difference': (y - x).mean(), 'ci low': np.nan,
               'ci high': np.nan, 't': np.nan, 'p': np.nan}
        if np.ptp(y - x) > 1e-12:  # the test needs some variation between the seed differences
            result = stats.ttest_rel(y, x)
            interval = result.confidence_interval(confidence)
            row.update({'ci low': interval.low, 'ci high': interval.high, 't': result.statistic,
                        'p': result.pvalue})
        rows.append(row)
    table = pd.DataFrame(rows, index=a.index)
    table['p (Holm)'] = holm(table['p']).to_numpy()
    return table


# McNemar's exact test on the same 10,000 images for each seed pair (A seed, B seed), per condition.
# 'A only' = images only A classifies correctly, 'B only' = only B; p from the exact binomial test on these counts.
def mcnemar_tests(correct_a, correct_b, seed_pairs, conditions):
    tables = {}
    for seed_a, seed_b in seed_pairs:
        rows = []
        for condition in conditions:
            a, b = correct_a[seed_a][condition], correct_b[seed_b][condition]
            a_only, b_only = int(np.sum(a & ~b)), int(np.sum(~a & b))
            p = stats.binomtest(min(a_only, b_only), a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
            rows.append({'A only': a_only, 'B only': b_only, 'p': p})
        table = pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(conditions, names=['noise', 'level']))
        table['p (Holm)'] = holm(table['p']).to_numpy()
        tables[f'seeds {seed_a}/{seed_b}' if seed_a != seed_b else f'seed {seed_a}'] = table
    return pd.concat(tables, axis=1)


# Per-class accuracy (%) from per-image correctness
def per_class_accuracy(correct, labels, num_classes):
    return 100 * np.bincount(labels, weights=correct, minlength=num_classes) / np.bincount(labels,
                                                                                          minlength=num_classes)


# Wilcoxon signed-rank test on the per-class accuracies (each model averaged over its seeds), per condition.
# Classes with the same accuracy in both models are left out (zero differences), as in the standard test.
def wilcoxon_tests(correct_a, correct_b, labels, num_classes, conditions):
    rows = []
    for condition in conditions:
        acc_a = np.mean([per_class_accuracy(c[condition], labels, num_classes) for c in correct_a.values()], axis=0)
        acc_b = np.mean([per_class_accuracy(c[condition], labels, num_classes) for c in correct_b.values()], axis=0)
        difference = acc_b - acc_a
        row = {'mean difference': difference.mean(), 'median difference': np.median(difference),
               'classes B better': int(np.sum(difference > 0)), 'classes A better': int(np.sum(difference < 0)),
               'ties': int(np.sum(difference == 0)), 'W': np.nan, 'p': np.nan}
        if np.any(difference != 0):
            result = stats.wilcoxon(acc_b, acc_a)
            row.update({'W': result.statistic, 'p': result.pvalue})
        rows.append(row)
    table = pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(conditions, names=['noise', 'level']))
    table['p (Holm)'] = holm(table['p']).to_numpy()
    return table


# Bootstrap 95% confidence interval of the accuracy difference B - A (in percentage points, each model averaged
# over its seeds): the 10,000 images are resampled with replacement; the same resamples for every condition.
def bootstrap_differences(correct_a, correct_b, conditions, n_boot=2000, confidence=0.95, seed=0, chunk=200):
    alpha = (1 - confidence) / 2
    rows = []
    for condition in conditions:
        a = np.mean([c[condition] for c in correct_a.values()], axis=0)
        b = np.mean([c[condition] for c in correct_b.values()], axis=0)
        per_image = b - a
        rng = np.random.default_rng(seed)
        boot = []
        for start in range(0, n_boot, chunk):
            index = rng.integers(0, len(per_image), size=(min(chunk, n_boot - start), len(per_image)))
            boot.append(100 * per_image[index].mean(axis=1))
        boot = np.concatenate(boot)
        rows.append({'A accuracy': 100 * a.mean(), 'B accuracy': 100 * b.mean(), 'difference': 100 * per_image.mean(),
                     'ci low': np.quantile(boot, alpha), 'ci high': np.quantile(boot, 1 - alpha)})
    return pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(conditions, names=['noise', 'level']))


# One row per condition: accuracies, the difference B - A with its bootstrap 95% CI, and every test's result
# (p-values Holm-adjusted); McNemar: in how many seed pairs p (Holm) < alpha, and which model was better there
def tests_summary(name_a, name_b, bootstrap, wilcoxon, mcnemar, t_tests=None, alpha=0.05):
    table = pd.DataFrame({f'{name_a} acc': bootstrap['A accuracy'], f'{name_b} acc': bootstrap['B accuracy'],
                          'difference (pp)': bootstrap['difference'], 'bootstrap ci low': bootstrap['ci low'],
                          'bootstrap ci high': bootstrap['ci high']})
    if t_tests is not None:
        table['t-test p (Holm)'] = t_tests['p (Holm)']
    table['Wilcoxon p (Holm)'] = wilcoxon['p (Holm)']
    pairs = list(mcnemar.columns.get_level_values(0).unique())

    def significant(row):
        better_b = [row[(p, 'B only')] > row[(p, 'A only')] for p in pairs if row[(p, 'p (Holm)')] < alpha]
        return f'{len(better_b)}/{len(pairs)} ({name_b} better {sum(better_b)}, {name_a} better ' \
               f'{len(better_b) - sum(better_b)})'

    table['McNemar significant'] = mcnemar.apply(significant, axis=1)
    return table


# All results of one model: {seed: robustness summary} and {seed: {condition: correct per image}}
def summarise_model(predictions):
    return ({seed: robustness_summary(p) for seed, p in predictions.items()},
            {seed: correct_by_condition(p) for seed, p in predictions.items()})

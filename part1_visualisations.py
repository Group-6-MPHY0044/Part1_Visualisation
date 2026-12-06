from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

DATA_DIR = Path('.')
OUTPUT_DIR = DATA_DIR / 'part1_figures'
OUTPUT_DIR.mkdir(exist_ok=True)

def read_csv_checked(filename, required_columns):
    path = DATA_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(
            f'{filename} was not found. Place it in the notebook folder.\n'
            f'Current working directory: {DATA_DIR.resolve()}'
        )
    df = pd.read_csv(path, encoding='utf-8-sig', dtype={'pattern': str})
    df.columns = df.columns.str.strip()
    missing = set(required_columns) - set(df.columns)
    if missing:
        raise ValueError(f'{filename} is missing columns: {sorted(missing)}')
    if 'outcome' in df:
        df['outcome'] = df['outcome'].astype(str).str.strip().str.lower()
    return df

simple = read_csv_checked(
    'simple_rt_01(2).csv', ['pressed', 'reaction_time_ms'])
recognition = read_csv_checked(
    'recognition_P01_04(2).csv', ['outcome', 'latency_ms'])
choice = read_csv_checked(
    'part1 iii data.csv', ['outcome', 'reaction_time_ms'])


def get_rt(df, mask, column, label):
    x = pd.to_numeric(df.loc[mask, column], errors='raise').to_numpy(dtype=float)
    if len(x) == 0 or not np.all(np.isfinite(x) & (x > 0)):
        raise ValueError(f'{label}: response times are missing, nonpositive, or empty.')
    return x


rt = {
    'Simple': get_rt(simple, simple['pressed'] == 1,
                     'reaction_time_ms', 'Simple'),
    'Recognition': get_rt(recognition, recognition['outcome'] == 'hit',
                          'latency_ms', 'Recognition'),
    'Choice': get_rt(choice, choice['outcome'] == 'correct',
                     'reaction_time_ms', 'Choice'),
}
incorrect_rt = get_rt(choice, choice['outcome'] == 'wrong_sensor',
                      'reaction_time_ms', 'Choice incorrect')
no_response_n = int((choice['outcome'] == 'no_response').sum())

print('Figure 1 sample sizes: ' + ', '.join(f'{k} = {len(v)}' for k, v in rt.items()))
print(f'Figure 2: correct = {len(rt["Choice"])}, incorrect = {len(incorrect_rt)}; '
      f'{no_response_n} no-response trials excluded.')

def fit_models(x):
    n = len(x)
    if n <= 4 or np.std(x) == 0:
        raise ValueError('Distribution fitting requires at least 5 nonconstant RT values.')

    models = {
        'Normal': (stats.norm, stats.norm.fit(x), 2),
        'Lognormal': (stats.lognorm, stats.lognorm.fit(x, floc=0), 2),
        'Gamma': (stats.gamma, stats.gamma.fit(x, floc=0), 2),
    }

    candidates = []
    starts = []
    for k0 in (0.2, 1.0, 3.0, 10.0):
        sigma0 = np.std(x, ddof=0) / np.sqrt(1 + k0**2)
        mu0 = np.mean(x) - k0 * sigma0
        starts.append((k0, mu0, sigma0))
    for k0 in (10.0, 100.0):
        starts.append((k0, x.min()-1, (x.mean()-x.min())/k0))
    for k0, mu0, sigma0 in starts:
        params = stats.exponnorm.fit(x, k0, loc=mu0, scale=sigma0)
        log_likelihood = np.sum(stats.exponnorm.logpdf(x, *params))
        if np.isfinite(log_likelihood):
            candidates.append((log_likelihood, params))
    if not candidates:
        raise RuntimeError('ex-Gaussian fitting failed. Check the input data.')
    best_ll, best_params = max(candidates, key=lambda item: item[0])
    # Check the sigma -> 0 boundary before reporting a regular ex-Gaussian fit.
    boundary_ll = -n * (1 + np.log(x.mean() - x.min()))
    unstable = (best_params[2] < 0.001*np.std(x)
                or boundary_ll > best_ll + 1e-6)
    if not unstable:
        models['ex-Gaussian'] = (stats.exponnorm, best_params, 3)

    fits = {}
    for name, (distribution, params, k) in models.items():
        log_likelihood = np.sum(distribution.logpdf(x, *params))
        if not np.isfinite(log_likelihood):
            raise RuntimeError(f'{name} produced a nonfinite log-likelihood.')
        aicc = 2*k - 2*log_likelihood + 2*k*(k+1)/(n-k-1)
        fits[name] = {'distribution': distribution, 'params': params, 'aicc': aicc}
    return fits, unstable


all_fits = {}
for task, x in rt.items():
    fits, unstable = fit_models(x)
    all_fits[task] = fits
    ranking = sorted(fits, key=lambda name: fits[name]['aicc'])
    print(f'\n{task} - AICc (lower is better; compare models within this task only):')
    print('; '.join(f'{name}: {fits[name]["aicc"]:.2f}' for name in ranking))
    if unstable:
        print('ex-Gaussian approaches a degenerate boundary; excluded from regular '
              'AICc ranking and parameter interpretation.')
    else:
        K, mu, sigma = fits['ex-Gaussian']['params']
        tau = K * sigma
        print(f'ex-Gaussian: mu={mu:.2f}, sigma={sigma:.2f}, tau={tau:.2f} ms')

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 11,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.titleweight': 'normal', 'figure.dpi': 120,
    'savefig.dpi': 300, 'pdf.fonttype': 42,
})
colors = {'Simple': '#4477AA', 'Recognition': '#228877', 'Choice': '#CC8844'}

all_rt = np.concatenate(list(rt.values()))
bin_width = 50
xmin = max(0, np.floor(all_rt.min()/100)*100 - 100)
xmax = np.ceil(all_rt.max()/100)*100 + 100
bins = np.arange(xmin, xmax + bin_width, bin_width)
grid = np.linspace(xmin, xmax, 1200)

fig1, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharex=True, sharey=True)
for letter, ax, (task, x) in zip('abc', axes, rt.items()):
    color = colors[task]
    ax.hist(x, bins=bins, density=True, color=color, alpha=0.35,
            edgecolor='white', linewidth=0.7)
    kde = stats.gaussian_kde(x, bw_method='scott')
    ax.plot(grid, kde(grid), color=color, linewidth=2, label='KDE')
    fits = all_fits[task]
    best = min(fits, key=lambda name: fits[name]['aicc'])
    fit = fits[best]
    ax.plot(grid, fit['distribution'].pdf(grid, *fit['params']),
            color='#333333', linestyle='--', linewidth=1.7,
            label=f'Lowest AICc*: {best}')
    ax.set_title(f'({letter}) {task} (n={len(x)})', pad=12)
    ax.set_xlabel('Reaction time (ms)')
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(bottom=0)
    ax.grid(axis='y', alpha=0.18)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc='upper right')

axes[0].set_ylabel('Probability density (1/ms)')
fig1.suptitle('Figure 1. Reaction time distributions', fontsize=14, y=0.98)
fig1.text(0.5, 0.015,
          'Valid responses only: Simple presses, Recognition hits, Choice correct presses. '
          'Bin width: 50 ms.\n'
          '*Among stable candidate fits; AICc ranks relative support, not absolute fit quality.',
          ha='center', fontsize=9, color='#555555')
fig1.tight_layout(rect=(0, 0.06, 1, 0.93))

correct_rt = rt['Choice']
med_correct = float(np.median(correct_rt))
med_incorrect = float(np.median(incorrect_rt))
median_difference = med_incorrect - med_correct

fig2, ax = plt.subplots(figsize=(7.8, 5.3))
rng = np.random.default_rng(2026)
for position, values, color in [(0, correct_rt, '#4477AA'),
                                 (1, incorrect_rt, '#CC8844')]:
    jitter = rng.uniform(-0.12, 0.12, size=len(values))
    ax.scatter(position + jitter, values, s=29, color=color,
               alpha=0.68, edgecolors='white', linewidths=0.4, zorder=3)
    median = float(np.median(values))
    ax.hlines(median, position-0.25, position+0.25,
              color='black', linewidth=2.2, zorder=4,
              label='Median' if position == 0 else None)
    ax.annotate(f'{median:.0f} ms', xy=(position+0.25, median),
                xytext=(6, 6), textcoords='offset points', fontsize=10)

ax.set_xticks([0, 1])
ax.set_xticklabels([f'Correct (n={len(correct_rt)})',
                    f'Incorrect (n={len(incorrect_rt)})'])
ax.set_xlim(-0.5, 1.65)
ax.set_ylim(0, max(correct_rt.max(), incorrect_rt.max()) * 1.12)
ax.set_xlabel('Response outcome')
ax.set_ylabel('Reaction time (ms)')
ax.set_title('Figure 2. Choice reaction time by response correctness', pad=16)
ax.grid(axis='y', alpha=0.18)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc='upper right')
ax.text(0.5, 0.95,
        f'Median difference (incorrect - correct) = {median_difference:.1f} ms',
        transform=ax.transAxes, ha='center', va='top', fontsize=10)
fig2.text(0.5, 0.015,
          f'Incorrect = wrong-sensor presses; {no_response_n} no-response trials excluded.\n'
          'Descriptive comparison only; no significance test or confidence interval.',
          ha='center', fontsize=9, color='#555555')
fig2.tight_layout(rect=(0, 0.075, 1, 1))

for fig, name in [(fig1, 'Figure1_RT_distributions'),
                   (fig2, 'Figure2_Choice_correctness')]:
    fig.savefig(OUTPUT_DIR / f'{name}.png', dpi=300, bbox_inches='tight')
    fig.savefig(OUTPUT_DIR / f'{name}.pdf', bbox_inches='tight')
plt.show()

print(f'\nChoice medians: correct = {med_correct:.1f} ms, '
      f'incorrect = {med_incorrect:.1f} ms; '
      f'difference (incorrect - correct) = {median_difference:.1f} ms.')
print(f'Figures saved to: {OUTPUT_DIR.resolve()}')

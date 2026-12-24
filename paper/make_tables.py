"""Regenerate every number in main.tex from the result files."""
from pathlib import Path
import pandas as pd

R = Path(__file__).resolve().parents[1] / 'results'
P = Path(__file__).resolve().parent
NAMES = dict(adult='Adult', diamonds='Diamonds', flights='Flights')
METHODS = dict(disagreement_sequential='Disagreement, sequential', uniform_sequential='All records, sequential',
               v03_paired_bound='v0.3 paired bound', hoeffding='Hoeffding')


def table(name, header, rows):
    body = ' \\\\\n'.join(' & '.join(map(str, r)) for r in rows)
    (P / name).write_text('\\begin{tabular}{l' + 'r' * (len(header) - 1) + '}\n\\toprule\n' +
                          ' & '.join(header) + ' \\\\\n\\midrule\n' + body + ' \\\\\n\\bottomrule\n\\end{tabular}\n')


c = pd.read_csv(R / 'class_check.csv')
rows = []
for (d, mode), g in c.groupby(['dataset', 'mode']):
    rows.append([NAMES[d], mode, f'{int(g.certified.sum())}/{len(g)}', f'{100*g.feature_cost_saving.mean():.1f}',
                 f'{g.labels_bought.mean():.0f}', f'{100*g.true_delta.mean():.2f}',
                 f'{100*g.true_delta_class0.max():.2f}', f'{100*g.true_delta_class1.max():.2f}'])
table('tab_main.tex', ['Data', 'Plan', 'Cert.', 'Saving \\%', 'Labels', '$\\Delta$ (pp)',
                       'worst $\\Delta_0$', 'worst $\\Delta_1$'], rows)

m = pd.read_csv(R / 'label_methods.csv')
rows = []
for k, label in METHODS.items():
    row = [label]
    for d in NAMES:
        g = m[(m.method == k) & (m.dataset == d)]
        row.append(f'{g.labels.mean():.0f} ({int(g.certified.sum())}/{len(g)})')
    rows.append(row)
table('tab_labels.tex', ['Method', *NAMES.values()], rows)

k = pd.read_csv(R / 'calibration.csv')
table('tab_calib.tex', ['Data', 'exact', 'sequential', 'naive', 'naive, peeking'],
      [[NAMES[r.dataset], f'{r.false_accept_exact:.3f}', f'{r.false_accept_sequential:.3f}',
        f'{r.false_accept_naive:.3f}', f'{r.false_accept_naive_with_peeking:.3f}'] for r in k.itertuples()])

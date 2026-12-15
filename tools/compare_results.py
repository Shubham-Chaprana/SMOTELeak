"""Compare condition-level means from the original and reproduced simulations."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1] / 'results/reproduction'
KEYS = ['N', 'Balance', 'repetition']
COLS = ['Correct', 'Incorrect', 'Inflation']


def summarize(path, reproduced=False):
    frame = pd.read_csv(path, keep_default_na=False)
    expected = pd.MultiIndex.from_product([[100, 250, 500, 1000], range(5, 101, 5), range(100)], names=KEYS)
    actual = pd.MultiIndex.from_frame(frame[KEYS])
    if actual.has_duplicates or len(actual) != len(expected) or len(expected.difference(actual)):
        raise ValueError(f'Invalid simulation keys: {path}')
    failed = (frame.N == 100) & (frame.Balance == 5)
    if reproduced and not (frame.error.ne('') == failed).all():
        raise ValueError('Unexpected reproduction failures.')
    for col in COLS[:2]:
        if not frame.loc[failed, col].eq('').all():
            raise ValueError(f'Unexpected scores in failed records: {path}')
        frame.loc[~failed, col] = pd.to_numeric(frame.loc[~failed, col], errors='raise')
    frame = frame.loc[~failed].copy()
    for col in COLS[:2]:
        frame[col] = frame[col].astype(float)
        if not frame[col].between(0, 1).all():
            raise ValueError(f'Invalid scores: {path}')
    frame['Inflation'] = frame.Incorrect - frame.Correct
    return frame.groupby(KEYS[:2])[COLS].mean()


def compare(original, reproduced):
    a, b = summarize(original), summarize(reproduced, True)
    if not a.index.equals(b.index):
        raise ValueError('Simulation conditions do not match.')
    merged = a.join(b, lsuffix='_original', rsuffix='_ours')
    stats = {}
    for col in COLS:
        x, y = merged[col + '_original'], merged[col + '_ours']
        delta = y - x
        correlation = None
        if x.nunique() > 1 and y.nunique() > 1:
            correlation = float(x.corr(y))

        stats[col] = {
            'original_mean': float(x.mean()),
            'ours_mean': float(y.mean()),
            'mae': float(delta.abs().mean()),
            'rmse': float(np.sqrt((delta**2).mean())),
            'correlation': correlation,
        }
    return merged, stats

def plot_comparison(merged, output):
    data = merged.reset_index()
    sizes = sorted(data['N'].unique())

    fig, axes = plt.subplots(
        2, 2, figsize=(10, 7),
        sharex=True, sharey=True
    )

    for ax, n in zip(axes.flat, sizes):
        subset = data[data['N'] == n].sort_values('Balance')

        for col, color in [
            ('Correct', 'tab:blue'),
            ('Incorrect', 'tab:orange')
        ]:
            ax.plot(
                subset['Balance'],
                subset[col + '_original'],
                color=color,
                linestyle='--',
                label=f'{col} (original)'
            )

            ax.plot(
                subset['Balance'],
                subset[col + '_ours'],
                color=color,
                linestyle='-',
                label=f'{col} (reproduced)'
            )

        ax.set_title(f'N = {n}')
        ax.set_ylim(0.4, 1.0)
        ax.grid(alpha=0.2)

    handles, labels = axes.flat[0].get_legend_handles_labels()

    fig.legend(
        handles, labels,
        loc='upper center',
        ncol=2,
        frameon=False
    )

    fig.supxlabel('Minority-to-majority ratio (%)')
    fig.supylabel('Mean ROC-AUC')
    fig.tight_layout(rect=(0, 0, 1, 0.90))

    fig.savefig(
        output / 'comparison.png',
        dpi=300,
        bbox_inches='tight'
    )

    svg = output / 'comparison.svg'
    fig.savefig(svg, bbox_inches='tight')
    plt.close(fig)

    content = svg.read_text(encoding='utf-8')
    svg.write_text(
        '\n'.join(
            line.rstrip() for line in content.splitlines()
        ) + '\n',
        encoding='utf-8'
    )

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, default=ROOT / 'comparison/original_raw.csv')
    parser.add_argument('--reproduced', type=Path, default=ROOT / 'full/raw.csv')
    parser.add_argument('--output', type=Path, default=ROOT / 'comparison')
    args = parser.parse_args()
    merged, stats = compare(args.original, args.reproduced)
    args.output.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.output / 'condition_comparison.csv')
    (args.output / 'metrics.json').write_text(json.dumps(stats, indent=2) + '\n', encoding='utf-8')
    plot_comparison(merged, args.output)
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()

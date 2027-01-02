"""Join the Python and MATLAB design checks and report the largest difference per quantity.

Writes results/tables/design_check_comparison.csv.

    PYTHONPATH=src/python python -m analysis.compare_design_check
"""

import pandas as pd

KEYS = ['quantity', 'h', 'theta']


def main():
    p = pd.read_csv('results/tables/design_check_python.csv')
    m = pd.read_csv('src/matlab/results/design_check_matlab.csv')
    for d in (p, m):
        d['h'] = d['h'].round(3)
        d['theta'] = d['theta'].round(3)
    j = p.merge(m, on=KEYS, how='outer', suffixes=('_python', '_matlab'))
    j['abs_diff'] = (j.value_python - j.value_matlab).abs()
    j.to_csv('results/tables/design_check_comparison.csv', index=False)
    worst = j.assign(group=j.quantity.str.replace(r'_(nominal|robust)$', '', regex=True)) \
             .groupby('group').abs_diff.max()
    print(worst.to_string())
    print(f'rows {len(j)}, missing on one side: {j[["value_python", "value_matlab"]].isna().any(axis=1).sum()}')


if __name__ == '__main__':
    main()

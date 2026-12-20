"""Reconcile raw protocol trajectories and reported outcomes with the plan."""
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

run = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('runs/pdf_protocol')
split = Path(sys.argv[2]) if len(sys.argv) > 2 else Path('official')
with (split / 'split.csv').open() as f:
    rows = list(csv.DictReader(f))
assert len(rows) == len({r['id'] for r in rows}) == len({r['source'] for r in rows}) == 500
groups = 'ABCD'


def stage(name):
    ids = [r['id'] for r in rows if r['split'] == name]
    folder = run / name
    assert set(ids) == {p.stem for p in folder.glob('*.json') if p.stem.isdigit()}
    return [json.loads((folder / f'{uid}.json').read_text()) for uid in ids]


cal, test = stage('cal'), stage('test')
assert len(cal) == 200 and len(test) == 240
k = math.ceil((len(cal) + 1) * .95)
assert k == 191
thresholds = json.loads((run / 'cal' / 'summary.json').read_text())
report = json.loads((run / 'test' / 'summary.json').read_text())
assert report['accuracy'] == sum(r['correct'] for r in test) / len(test)
result = {}
for group in groups:
    scores, first = [], []
    for r in cal:
        path = r[group]['trajectory']
        assert len(path) == 20 and path[-1] == r['y']
        s = 1 + max([0] + [j for j, p in enumerate(path, 1) if p != r['y']])
        f = path.index(r['y']) + 1
        assert (s, f, s > f) == (r[group]['score'], r[group]['first'], r[group]['flip'])
        sizes = r[group]['sizes']
        assert sizes[-1] == 392 and all(a <= b for a, b in zip(sizes, sizes[1:]))
        scores.append(s)
        first.append(f)
    q = sorted(scores)[k - 1]
    assert q == thresholds[group]['q'] and sorted(first)[k - 1] == thresholds[group]['first_q']
    matches = 0
    for r in test:
        datum = r[group]
        assert datum['q'] == q and datum['hit'] == (datum['pred'] == r['y'])
        matches += datum['hit']
    np.testing.assert_allclose(matches / len(test), report[group]['hit'])
    np.testing.assert_allclose(np.mean([r[group]['volume'] for r in test]), report[group]['volume'])
    result[group] = {'q': q, 'matches': matches, 'flip_count': sum(a > b for a, b in zip(scores, first))}
for group in 'AC':
    delta = np.array([r[group]['volume'] - r['D']['volume'] for r in test])
    dist = np.random.default_rng(2026).choice(delta, (2000, len(delta))).mean(1)
    confidence = np.quantile(dist, [.025, .975])
    reported = report[f'{group}-D']
    np.testing.assert_allclose(delta.mean(), reported['saving'])
    np.testing.assert_allclose(confidence, reported['ci'])
    assert reported['passes'] == (report[group]['hit'] >= .95 and report['D']['hit'] >= .95
                                   and delta.mean() >= .05 and confidence[0] > 0)
result['full_correct'] = sum(r['correct'] for r in test)
result['both_directions_correct_before_naturalness_review'] = sum(r['both_correct'] for r in test)
result['naturalness_reviewed'] = report['direction']['included']
result['k'] = k
print(json.dumps(result, indent=2))

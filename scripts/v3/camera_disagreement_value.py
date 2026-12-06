"""Fit paired Monte Carlo advantages in the training environment or score them using NumPy."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np


def features(x):
    x = np.asarray(x, dtype=np.float64)
    return np.concatenate((x[..., :54], x[..., :54] - x[..., 54:108]), axis=-1)


def paired_returns(branch):
    vals = []
    for r in branch['runs']:
        terminal = {'success': 1., 'collision': -.20, 'lost': -.20, 'timeout': 0.}[r['ending']]
        vals.append(terminal - .02 * r['time_s'] / r['deadline_s'] - .02 * min(r['near_s'], 2.))
    return np.array(vals) - vals[2]


def save_weights(path, **data):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **data)
    if path.exists() and tmp.read_bytes() != path.read_bytes():
        raise ValueError(f'Frozen estimator changed at {path}')
    tmp.replace(path)


def fit(folder):
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.linear_model import Ridge
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.preprocessing import StandardScaler

    rows = sum((json.loads(p.read_text()) for p in sorted((folder / 'train').glob('branches_*.json'))), [])
    panel = json.loads((folder / 'route_sets.json').read_text())['train']
    if [r['case'] for r in rows] != panel:
        raise ValueError('Incomplete or out-of-order training data')
    data = [r for r in rows if r['x'] is not None]
    x = features([r['x'] for r in data])
    y = np.stack([paired_returns(r) for r in data])
    normalizer = StandardScaler().fit(x)
    z = normalizer.transform(x)
    common = dict(mean=normalizer.mean_, scale=normalizer.scale_)

    def fit_one(name):
        path = folder / (name + '.npz')
        if name == 'ridge':
            model = Ridge(alpha=100.).fit(z, y)
            save_weights(path, **common, coef=model.coef_, bias=model.intercept_)
        elif name == 'neighbors':
            # Direct Euclidean distances preserve exact zero for a stored row.
            # The brute BLAS identity can give a positive distance to the row itself.
            model = KNeighborsRegressor(n_neighbors=32, weights='distance', algorithm='ball_tree').fit(z, y)
            save_weights(path, **common, z=z, y=y)
        else:
            model = ExtraTreesRegressor(n_estimators=256, min_samples_leaf=12, max_features=.8,
                                        random_state=41017, n_jobs=1).fit(z, y)
            trees = [tree.tree_ for tree in model.estimators_]
            offsets = np.cumsum([0] + [tree.node_count for tree in trees[:-1]])
            save_weights(path, **common, roots=offsets, threshold=np.concatenate([t.threshold for t in trees]),
                         feature=np.concatenate([t.feature for t in trees]), value=np.concatenate([t.value[:, :, 0] for t in trees]),
                         left=np.concatenate([np.where(t.children_left < 0, -1, t.children_left + o) for t,o in zip(trees,offsets)]),
                         right=np.concatenate([np.where(t.children_right < 0, -1, t.children_right + o) for t,o in zip(trees,offsets)]))
        # Compare portable inference to the estimator, including at off-training points.
        check = np.concatenate((x[::7], .75*x[::7] + .25*np.roll(x[::7],1,axis=0)))
        values = Value(name, path)
        scores = np.stack([values.predict_features(s) for s in check])
        np.testing.assert_allclose(scores, model.predict(normalizer.transform(check)), rtol=1e-9, atol=1e-10)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fit_one, ('ridge', 'forest', 'neighbors')))


class Value:
    def __init__(self, name, path):
        self.name = name
        with np.load(path, allow_pickle=False) as archive:
            self.data = dict(archive)

    def predict_features(self, state):
        d = self.data
        z = (state - d['mean']) / d['scale']
        if self.name == 'ridge':
            return d['coef'] @ z + d['bias']
        if self.name == 'neighbors':
            dist = np.linalg.norm(d['z'] - z, axis=1)
            near = np.argsort(dist, kind='stable')[:32]
            exact = near[dist[near] == 0.]
            if len(exact):
                return d['y'][exact].mean(0)
            return np.average(d['y'][near], weights=1 / dist[near], axis=0)

        z = z.astype(np.float32)  # sklearn trees compare float32 inputs.
        node = d['roots'].copy()
        active = d['left'][node] >= 0
        while active.any():
            n = node[active]
            left = z[d['feature'][n]] <= d['threshold'][n]
            node[active] = np.where(left, d['left'][n], d['right'][n])
            active = d['left'][node] >= 0
        return d['value'][node].mean(0)

    def choose(self, x, margin):
        scores = self.predict_features(features(x))
        best = int(np.argmax(scores))
        if scores[best] - scores[2] <= margin or np.count_nonzero(scores == scores[best]) > 1:
            return 2
        return best


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    fit(parser.parse_args().folder)

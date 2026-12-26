"""Public real datasets used by the v1 experiments, with declared cost groups.

Costs are ILLUSTRATIVE units chosen for the experiment, not measured prices.
"""
import os, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd

CACHE = Path(os.environ.get('CML_DATA', Path(__file__).resolve().parents[1] / 'data_cache'))


def _fetch(url, name):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / name
    if not path.exists():
        tmp = path.with_suffix('.part')
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    return path


def _codes(frame):
    for c in frame.columns:
        if not pd.api.types.is_numeric_dtype(frame[c]):
            frame[c] = pd.Categorical(frame[c]).codes
    return frame.astype(np.float32)


def adult(seed):
    """UCI Adult (census income), mirrored by the SHAP project. Random split."""
    path = _fetch('https://raw.githubusercontent.com/shap/shap/master/data/adult.data', 'adult.data')
    names = ['age', 'workclass', 'fnlwgt', 'education', 'education_num', 'marital', 'occupation',
             'relationship', 'race', 'sex', 'capital_gain', 'capital_loss', 'hours', 'country', 'income']
    d = pd.read_csv(path, names=names, skipinitialspace=True)
    y = (d.pop('income') == '>50K').to_numpy(int)
    X = _codes(d.drop(columns=['fnlwgt', 'education']))
    cheap = ['age', 'workclass', 'education_num', 'marital', 'occupation', 'relationship', 'race', 'sex', 'country']
    extra = ['capital_gain', 'capital_loss', 'hours']
    order = np.random.default_rng(seed).permutation(len(y))
    a, b = int(.4 * len(y)), int(.6 * len(y))
    splits = [order[:a], order[a:b], order[b:]]
    return X, y, splits, cheap, extra, dict(name='adult', cheap_cost=1.0, extra_cost=4.0,
                                            split='random 40/20/40', task='income above 50K')


def flights(seed):
    """NYC 2013 departures (nycflights13). Chronological split; is a weather feed needed?"""
    from importlib.metadata import distribution
    root = distribution('nycflights13').locate_file('nycflights13/data')
    flights_df = pd.read_csv(root / 'flights.csv.zip')
    w = pd.read_csv(root / 'weather.csv').drop_duplicates(['origin', 'time_hour'])
    feed = ['temp', 'dewp', 'humid', 'wind_dir', 'wind_speed', 'precip', 'pressure', 'visib']
    d = flights_df.merge(w[['origin', 'time_hour'] + feed], on=['origin', 'time_hour'], how='left')
    d = d.dropna(subset=['arr_delay']).sort_values(['month', 'day', 'sched_dep_time'], kind='stable')
    y = (d.arr_delay >= 15).to_numpy(int)
    cheap = ['month', 'day', 'sched_dep_time', 'sched_arr_time', 'carrier', 'origin', 'dest', 'distance']
    X = _codes(d[cheap + feed].copy())
    month = d.month.to_numpy()
    # Train Jan-Aug, choose on Sep-Oct, audit the fixed Nov-Dec batch.
    splits = [np.flatnonzero(month <= 8), np.flatnonzero((month == 9) | (month == 10)),
              np.flatnonzero(month >= 11)]
    return X, y, splits, cheap, feed, dict(name='flights', cheap_cost=1.0, extra_cost=4.0,
                                           split='chronological: Jan-Aug / Sep-Oct / Nov-Dec',
                                           task='arrival delay of at least 15 minutes')


def diamonds(seed):
    """ggplot2 diamonds (seaborn mirror). Is expert grading needed for every stone?"""
    path = _fetch('https://raw.githubusercontent.com/mwaskom/seaborn-data/master/diamonds.csv', 'diamonds.csv')
    d = pd.read_csv(path)
    y = (d.pop('price') >= 5000).to_numpy(int)
    X = _codes(d)
    cheap, extra = ['carat', 'depth', 'table', 'x', 'y', 'z'], ['cut', 'color', 'clarity']
    order = np.random.default_rng(seed).permutation(len(y))
    a, b = int(.4 * len(y)), int(.6 * len(y))
    splits = [order[:a], order[a:b], order[b:]]
    return X, y, splits, cheap, extra, dict(name='diamonds', cheap_cost=1.0, extra_cost=10.0,
                                            split='random 40/20/40', task='price of at least USD 5000')


DATASETS = dict(adult=adult, flights=flights, diamonds=diamonds)

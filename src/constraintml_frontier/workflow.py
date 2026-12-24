"""Lock predictions, then certify with as few labels as the data allow.

Works with predictions from ANY model. Two files of state: the lock (written
once, before labelling) and a labels file that you extend round by round.
Re-running the audit with more labels is valid because the test is anytime-valid
and the labelling order was fixed in the lock.
"""
import hashlib, json, secrets
from pathlib import Path
import numpy as np
import pandas as pd
from .disagreement import audit_ladder, priority_order, LabelStore


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read(path, **kw):
    path = str(path)
    return pd.read_parquet(path) if path.lower().endswith('.parquet') else pd.read_csv(path, **kw)


def _label(v):
    """Compare classes by value, so that '1', '1.0' and ' 1 ' are the same class."""
    v = str(v).strip()
    try:
        x = float(v)
    except ValueError:
        return v
    return str(int(x)) if x.is_integer() else v


def lock(predictions, unit_id, reference, candidates, out, *, strata=None,
         epsilon=.01, alpha=.05, seed=None, classes=None):
    """Freeze the batch, the candidate order (safest first), and the contract."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f'output exists: {out}')
    if not 0 < epsilon <= 1 or not 0 < alpha < 1:
        raise ValueError('invalid contract')
    df = _read(predictions, dtype=str)
    need = [unit_id, reference, *candidates] + ([strata] if strata else [])
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f'missing columns: {missing}')
    if df[need].isna().any().any() or df[unit_id].duplicated().any():
        raise ValueError('IDs must be unique and no value may be missing')
    seed = secrets.randbits(63) if seed is None else int(seed)
    out.mkdir(parents=True)
    vocabulary = sorted({_label(v) for c in [reference, *candidates] for v in df[c]}
                        | {_label(v) for v in (classes or [])})
    df[need].astype(str).to_csv(out / 'predictions.locked.csv', index=False)
    spec = dict(unit_id=unit_id, reference=reference, candidates=list(candidates), strata=strata,
                epsilon=epsilon, alpha=alpha, seed=seed, units=len(df), classes=vocabulary,
                predictions_sha256=_digest(out / 'predictions.locked.csv'))
    (out / 'lock.json').write_text(json.dumps(spec, indent=2))
    return spec


def audit(lock_dir, labels=None, target=None, *, request=200):
    """Run the fixed-sequence audit on whatever labels exist so far."""
    lock_dir = Path(lock_dir)
    spec = json.loads((lock_dir / 'lock.json').read_text())
    path = lock_dir / 'predictions.locked.csv'
    if _digest(path) != spec['predictions_sha256']:
        raise ValueError('locked predictions were modified')
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    known = {}
    if labels is not None:
        lab = _read(labels, dtype=str).dropna(subset=[target])
        if lab[spec['unit_id']].duplicated().any():
            raise ValueError('duplicate IDs in labels')
        unknown = set(lab[spec['unit_id']].astype(str)) - set(df[spec['unit_id']])
        if unknown:
            raise ValueError(f'labels for units outside the batch, e.g. {sorted(unknown)[:3]}')
        known = dict(zip(lab[spec['unit_id']].astype(str), lab[target].map(_label)))
        # A mistyped label makes both models 'wrong', which looks like no harm.
        stray = sorted(set(known.values()) - set(spec['classes']))
        if stray:
            raise ValueError(f'labels not among the locked classes {spec["classes"]}: {stray[:5]} '
                             '(declare extra classes with --classes when locking)')
    ids = df[spec['unit_id']].to_numpy()
    reference = df[spec['reference']].map(_label).to_numpy()
    ladder = [df[c].map(_label).to_numpy() for c in spec['candidates']]
    store = LabelStore(lambda i: known.get(ids[i]))
    result = audit_ladder(ladder, reference, store, priority_order(len(df), spec['seed']),
                          epsilon=spec['epsilon'], alpha=spec['alpha'],
                          strata=df[spec['strata']].to_numpy() if spec['strata'] else None,
                          request=request)
    k = result['certified_rung']
    result['certified_candidate'] = spec['candidates'][k] if k >= 0 else None
    result['ids_to_label_next'] = [str(ids[i]) for i in result.pop('needed_units')][:request]
    for rung in result['rungs']:
        for g in rung['groups'].values():
            g.pop('needs', None)
    return result

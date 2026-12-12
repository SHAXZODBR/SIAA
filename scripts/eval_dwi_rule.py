#!/usr/bin/env python3
"""
================================================================================
  SENTINEL — MEASURE THE RESTRICTED-DIFFUSION RULE (src/inference/dwi_lesion.py)
================================================================================
  Three checks, each prints COUNTS ONLY (never a study or patient identifier):

  1. parity     --cache DIR [--detections FILE]
       Run the production rule on the experiment's cached arrays (one .npz per
       study: dwi, adc, z_dwi, z_adc) and, when the experiment's own
       detections.json is given, require the same regions study by study.
       Also shows what the production guards change (they must change nothing
       on data the rule was measured on).

  2. evaluate   --cache DIR --priority CSV [--studies CSV] [--index CSV]
       Join the detections with the report labels (scripts/report_priority.py
       output; reason 'recent_infarct' is the positive class) and print
       sensitivity, the flag rate without a priority finding, the AUC of the
       largest region's volume with a patient bootstrap, old infarcts, age bands.

  3. raw        --raw DIR [--cache DIR] [--limit N]
       DIR holds one folder per study with the original DICOM. Runs the
       production LOADER (src/pipeline/diffusion_series.py) and the rule, and,
       when the same study is in --cache, compares the loader's arrays with the
       cached ones voxel by voxel. This is the proof that the app sees what the
       experiment saw: run it whenever the clinic drive is mounted.

  Rule of use: the labels of a batch are joined ONCE for a frozen RULE_VERSION.
  A changed rule is measured on studies it has never seen.

  Examples
    python scripts/eval_dwi_rule.py parity --cache ~/SIAA_DATA/derived/new1_brain_v2 \\
        --detections ~/SIAA_DATA/experiments/dwi_infarct_2026-12/detections.json
    python scripts/eval_dwi_rule.py evaluate --cache ~/SIAA_DATA/derived/new1_brain_v2 \\
        --priority data/new1_priority.csv --studies data/sets/new1/studies.csv --index data/new1_index.csv
    python scripts/eval_dwi_rule.py raw --raw /Volumes/Transcend/new1 --cache ~/SIAA_DATA/derived/new1_brain_v2 --limit 40
================================================================================
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.inference import dwi_lesion as R  # noqa: E402


def _run_cached(path: Path, guards: bool) -> tuple[str, dict]:
    try:
        z = np.load(path, allow_pickle=False)
        if 'dwi' not in z or 'adc' not in z:
            return path.stem, {'ok': False, 'why': 'no dwi/adc'}
        res = R.detect_arrays(z['dwi'], z['adc'], z['z_dwi'], z['z_adc'], guards=guards)
    except Exception as e:
        return path.stem, {'ok': False, 'why': type(e).__name__}
    if not res.ok:
        return path.stem, {'ok': False, 'why': res.reason}
    return path.stem, {'ok': True, 'comps': [r.as_dict() for r in res.regions], 'total_ml': round(res.total_ml, 3),
                       'tissue_adc_median': round(res.tissue_adc_median)}


def _one_guarded(p):
    return _run_cached(p, True)


def _one_plain(p):
    return _run_cached(p, False)


def run_cache(cache: Path, guards: bool, workers: int) -> dict:
    files = sorted(cache.glob('*.npz'))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return dict(ex.map(_one_guarded if guards else _one_plain, files, chunksize=8))


def cmd_parity(a) -> int:
    plain = run_cache(a.cache, False, a.workers)
    guarded = run_cache(a.cache, True, a.workers)
    ok = [k for k, r in plain.items() if r['ok']]
    flagged = [k for k in ok if plain[k]['comps']]
    print(f'rule {R.RULE_VERSION} ({R.rule_fingerprint()[:12]}) | studies {len(plain)} | usable {len(ok)} | flagged {len(flagged)}')
    diff_guard = [k for k in plain if plain[k].get('ok') != guarded[k].get('ok')
                  or (plain[k].get('comps') or []) != (guarded[k].get('comps') or [])]
    print(f'production guards change the result of {len(diff_guard)} studies'
          + (': ' + str(collections.Counter(guarded[k].get('why', 'regions differ') for k in diff_guard)) if diff_guard else ''))
    rc = 0 if not diff_guard else 1
    if a.detections:
        exp = json.loads(Path(a.detections).read_text())['studies']
        miss = [k for k in exp if k not in plain]
        differ = 0
        for k, e in exp.items():
            p = plain.get(k)
            if p is None:
                continue
            if bool(e['ok']) != bool(p['ok']):
                differ += 1
                continue
            if not e['ok']:
                continue
            ev = [(c['ml'], c['slice']) for c in e['comps']]
            pv = [(c['volume_ml'], c['slice_index']) for c in p['comps']]
            # the experiment kept 3 decimals, the product reports 2: same region = same slice, volume within rounding
            same = len(ev) == len(pv) and all(es == ps and abs(em - pm) <= 0.006
                                              for (em, es), (pm, ps) in zip(ev, pv))
            if not same:
                differ += 1
        print(f'against the experiment: {len(exp)} studies, {len(miss)} missing here, {differ} with different regions')
        rc = rc or (1 if (miss or differ) else 0)
    return rc


def _auc(p, n) -> float:
    p, n = np.asarray(p, float), np.asarray(n, float)
    return float(((p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum()) / (len(p) * len(n)))


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float('nan'), float('nan')
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return max(0.0, c - h), min(1.0, c + h)


def cmd_evaluate(a) -> int:
    det = run_cache(a.cache, True, a.workers)
    pri = {r['study_folder']: r for r in csv.DictReader(Path(a.priority).open(encoding='utf-8-sig'))}
    st = ({r['study_folder']: r for r in csv.DictReader(Path(a.studies).open(encoding='utf-8-sig'))}
          if a.studies else {})
    ages: dict = {}
    if a.index:
        rows_i = list(csv.DictReader(Path(a.index).open(encoding='utf-8-sig')))
        age_col = next((c for c in rows_i[0] if c.lower() in ('age', 'patient_age', 'age_years')), None)
        folder_col = next((c for c in rows_i[0] if 'folder' in c.lower()), None)
        if age_col and folder_col:
            for r in rows_i:
                try:
                    ages[r[folder_col]] = float(str(r[age_col]).strip().rstrip('Yy').lstrip('0') or 'nan')
                except ValueError:
                    pass
    rows = []
    for k, d in det.items():
        if not d['ok'] or k not in pri or pri[k]['priority'] not in ('yes', 'no'):
            continue
        reasons = {t.strip() for t in pri[k]['reasons'].replace(';', ',').replace('|', ',').split(',') if t.strip()}
        rows.append(dict(pid=pri[k]['patient_id'], recent='recent_infarct' in reasons,
                         priority=pri[k]['priority'] == 'yes', reasons=reasons,
                         label=st.get(k, {}).get('label', ''),
                         big=d['comps'][0]['volume_ml'] if d['comps'] else 0.0,
                         age=ages.get(k, float('nan'))))
    pos = [r for r in rows if r['recent']]
    oth = [r for r in rows if r['priority'] and not r['recent']]
    neg = [r for r in rows if not r['priority']]
    print(f'rule {R.RULE_VERSION} ({R.rule_fingerprint()[:12]}) | studies with a result and a report label {len(rows)} '
          f'| patients {len({r["pid"] for r in rows})}')
    print(f'recent infarct in the report {len(pos)} | other priority finding {len(oth)} | no priority finding {len(neg)}')
    if not pos or not neg:
        print('not enough studies to evaluate')
        return 1
    for thr in (R.RULE['MIN_ML'], 0.30, 1.0):
        k1 = sum(r['big'] >= thr for r in pos)
        k2 = sum(r['big'] >= thr for r in neg)
        k3 = sum(r['big'] >= thr for r in oth)
        lo, hi = _wilson(k1, len(pos))
        lo2, hi2 = _wilson(k2, len(neg))
        print(f'largest region >= {thr:.2f} ml | recent infarct flagged {k1}/{len(pos)} (95% CI {lo:.2f}-{hi:.2f}) | '
              f'no priority finding flagged {k2}/{len(neg)} = {k2 / len(neg):.1%} (CI {lo2:.1%}-{hi2:.1%}) | '
              f'other priority flagged {k3}/{len(oth)}')
    a0 = _auc([r['big'] for r in pos], [r['big'] for r in neg])
    rng = np.random.default_rng(0)
    by = collections.defaultdict(list)
    for r in pos + neg:
        by[r['pid']].append(r)
    pids = sorted(by)
    bs = []
    for _ in range(1000):
        samp = [x for p_ in rng.choice(pids, len(pids)) for x in by[p_]]
        pp = [r['big'] for r in samp if r['recent']]
        nn = [r['big'] for r in samp if not r['recent']]
        if pp and nn:
            bs.append(_auc(pp, nn))
    print('AUC of the largest volume, recent infarct vs no priority finding: %.3f (95%% CI %.3f-%.3f)'
          % (a0, *np.percentile(bs, [2.5, 97.5])))
    thr = R.RULE['MIN_ML']
    old = [r for r in neg if r['label'] == 'stroke']
    if old:
        print(f'old infarct (report class stroke, not recent): flagged {sum(r["big"] >= thr for r in old)} of {len(old)}')
    if ages:
        for lo_, hi_, name in ((0, 40, 'under 40'), (40, 60, '40-59'), (60, 200, '60+')):
            g = [r for r in neg if lo_ <= r['age'] < hi_]
            print(f'  flag rate without a priority finding, age {name}: {sum(r["big"] >= thr for r in g)}/{len(g)}')
    print('other priority findings flagged, by reason:',
          dict(collections.Counter(t for r in oth if r['big'] >= thr for t in r['reasons'])))
    return 0


def cmd_raw(a) -> int:
    from src.pipeline.diffusion_series import load_diffusion_pair
    folders = sorted(p for p in Path(a.raw).iterdir() if p.is_dir())
    if a.limit:
        folders = folders[:a.limit]
    stats: collections.Counter = collections.Counter()
    why: collections.Counter = collections.Counter()
    factors: collections.Counter = collections.Counter()
    for d in folders:
        files = sorted(f for f in d.rglob('*') if f.is_file() and f.suffix.lower() in ('.dcm', '.ima', ''))
        if not files:
            stats['empty folder'] += 1
            continue
        pair = load_diffusion_pair(files)
        if not pair.ok:
            stats['no diffusion pair'] += 1
            why[pair.reason] += 1
            continue
        factors[pair.info.get('adc_unit_factor')] += 1
        res = R.detect_arrays(pair.dwi, pair.adc, pair.z_dwi, pair.z_adc)
        if not res.ok:
            stats['rule declined'] += 1
            why[res.reason.split('(')[0].strip()] += 1
        else:
            stats['flagged' if res.positive else 'not flagged'] += 1
        cached = (a.cache / f'{d.name}.npz') if a.cache else None
        if cached is not None and cached.is_file():
            z = np.load(cached, allow_pickle=False)
            if 'dwi' in z and 'adc' in z:
                same = (z['dwi'].shape == pair.dwi.shape and np.array_equal(z['dwi'], pair.dwi)
                        and z['adc'].shape == pair.adc.shape and np.array_equal(z['adc'], pair.adc))
                stats['arrays identical to the cache' if same else 'arrays DIFFER from the cache'] += 1
    print(f'rule {R.RULE_VERSION} | study folders {len(folders)} |', dict(stats))
    if why:
        print('reasons:', dict(why))
    print('ADC unit factors:', dict(factors))
    return 1 if stats['arrays DIFFER from the cache'] else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('parity')
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--detections')
    p.add_argument('--workers', type=int, default=8)
    p.set_defaults(fn=cmd_parity)
    e = sub.add_parser('evaluate')
    e.add_argument('--cache', type=Path, required=True)
    e.add_argument('--priority', required=True)
    e.add_argument('--studies')
    e.add_argument('--index')
    e.add_argument('--workers', type=int, default=8)
    e.set_defaults(fn=cmd_evaluate)
    r = sub.add_parser('raw')
    r.add_argument('--raw', required=True)
    r.add_argument('--cache', type=Path)
    r.add_argument('--limit', type=int, default=0)
    r.set_defaults(fn=cmd_raw)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == '__main__':
    sys.exit(main())

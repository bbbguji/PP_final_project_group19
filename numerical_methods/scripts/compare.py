#!/usr/bin/env python3
"""Compare identical pixel sets; report failures separately from shadow pixels."""
import argparse
import csv
import itertools
import math
import statistics
from pathlib import Path

VALID = {'Captured', 'Escaped'}
STATUS = VALID | {'MaxSteps', 'InvalidInit', 'NaNInf', 'StepFailure'}
CONFIG = ('width', 'height', 'stride', 'rays', 'max_steps')


def record(path):
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 1:
        raise ValueError(f'Expected a single record: {path}')
    return rows[0]


def ray_dir(path):
    # Accept a standalone run directory or a benchmark experiment directory.
    return path/'profile' if (path/'profile'/'ray_stats.csv').is_file() else path


def perf_time(path, run):
    if not (path/'benchmark.csv').is_file():
        return None
    with (path/'benchmark.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f'No benchmark rows: {path}')
    fields = (*CONFIG, 'version', 'method', 'threads', 'state_bytes', 'h', 'rtol', 'atol', 'h_initial', 'h_min', 'h_max')
    if any(r['build'] != 'performance' or any(r[k] != run[k] for k in fields) for r in rows):
        raise ValueError(f'Benchmark configuration does not match ray record: {path}')
    times = [float(r['compute_s']) for r in rows]
    if any(not math.isfinite(t) or t <= 0 for t in times):
        raise ValueError(f'Invalid benchmark time: {path}')
    return statistics.median(times)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline', type=Path)
    p.add_argument('target', type=Path)
    p.add_argument('--out', type=Path, help='Default: target/comparison.csv')
    a = p.parse_args()
    base, target = ray_dir(a.baseline), ray_dir(a.target)
    b, t = record(base/'run_stats.csv'), record(target/'run_stats.csv')
    if any(b[k] != t[k] for k in CONFIG):
        p.error('Different resolution, ray sample, or max step limit; comparison is not valid')
    n = int(b['rays'])
    mismatch = mask_mismatch = valid_mismatch = failures_b = failures_t = failed_either = both_valid = 0
    abs_sum = valid_sum = escaped_sum = both_escaped = 0
    with (base/'ray_stats.csv').open(newline='') as bf, (target/'ray_stats.csv').open(newline='') as tf:
        count = 0
        for i, (u, v) in enumerate(itertools.zip_longest(csv.DictReader(bf), csv.DictReader(tf))):
            w, h, stride = int(b['width']), int(b['height']), int(b['stride'])
            cols = (w-1)//stride+1
            expected = (str((i % cols)*stride), str((i//cols)*stride))
            if u is None or v is None or (u['x'], u['y']) != expected or (v['x'], v['y']) != expected:
                raise ValueError(f'Missing, duplicate or misaligned pixel at row {i}')
            count += 1
            s, q = u['status'], v['status']
            if s not in STATUS or q not in STATUS:
                raise ValueError(f'Unknown ray status at row {i}')
            x, y = float(u['brightness']), float(v['brightness'])
            if not (0 <= x <= 1 and 0 <= y <= 1):
                raise ValueError(f'Nonfinite/out-of-range brightness at row {i}')
            # Primary mismatch includes status changes involving failures; do not hide them as captured.
            mismatch += s != q
            mask_mismatch += (s == 'Escaped') != (q == 'Escaped')
            failures_b += s not in VALID
            failures_t += q not in VALID
            failed_either += s not in VALID or q not in VALID
            err = abs(x-y)
            abs_sum += err  # Full-image rendered brightness (failures render black).
            if s in VALID and q in VALID:
                both_valid += 1
                valid_mismatch += s != q
                valid_sum += err
            if s == q == 'Escaped':
                both_escaped += 1
                escaped_sum += err
    if count != n:
        raise ValueError(f'Expected {n} rays, got {count}')
    result = {'baseline': b['version'], 'baseline_method': b['method'], 'target': t['version'], 'target_method': t['method'],
              'rays': n, 'classification_mismatch_count': mismatch, 'classification_mismatch_pct': 100*mismatch/n,
              'rendered_mask_mismatch_pct': 100*mask_mismatch/n,
              'brightness_mae': abs_sum/n, 'both_valid_rays': both_valid,
              'both_valid_mismatch_count': valid_mismatch, 'both_valid_brightness_mae': valid_sum/both_valid if both_valid else '',
              'both_escaped_brightness_mae': escaped_sum/both_escaped if both_escaped else '',
              'baseline_failures': failures_b, 'target_failures': failures_t, 'either_failed': failed_either}
    tb, tt = perf_time(a.baseline, b), perf_time(a.target, t)
    if tb is not None and tt is not None and b['threads'] == t['threads']:
        result.update(baseline_median_s=tb, target_median_s=tt, speedup=tb/tt)
    else:
        result.update(baseline_median_s=tb if tb is not None else '', target_median_s=tt if tt is not None else '', speedup='')
        print('Speedup unavailable: matching performance benchmark runs and thread counts are required.')
    print('\n=== Comparison ===')
    for k, v in result.items():
        print(f'{k}: {v}')
    output = a.out or a.target/'comparison.csv'
    with output.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(result))
        writer.writeheader(); writer.writerow(result)
    print(f'Comparison saved: {output}')


if __name__ == '__main__':
    main()

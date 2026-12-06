#!/usr/bin/env python3
"""Repeat performance runs, then collect detailed per-ray data in a profile run."""
import argparse
import csv
import os
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_run(path):
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 1:
        raise ValueError(f'Expected one run record: {path}')
    return rows[0]


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--version', required=True, choices=[f'v{i}' for i in range(5)])
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--runs', type=int, default=5)
    p.add_argument('--out', type=Path, required=True, help='New experiment directory')
    p.add_argument('--skip-profile', action='store_true')
    p.add_argument('options', nargs=argparse.REMAINDER, help='Solver arguments after --')
    a = p.parse_args()
    opts = a.options[1:] if a.options and a.options[0] == '--' else a.options
    if a.threads < 1 or a.runs < 1:
        p.error('--threads and --runs must be positive')
    if any(x in opts for x in ('--out', '--no-ray-output', '--help')):
        p.error('The benchmark script manages output; do not forward these flags')
    out = a.out.resolve()
    if out.exists() and any(out.iterdir()):
        p.error(f'Output directory must be empty: {out}')
    out.mkdir(parents=True, exist_ok=True)
    # Fixed thread count and affinity for all methods. The caller may override affinity.
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), OMP_DYNAMIC='FALSE')
    env.setdefault('OMP_PROC_BIND', 'true')
    env.setdefault('OMP_PLACES', 'cores')
    rows = []
    for i in range(1, a.runs + 1):
        run = out / f'run_{i:02d}'
        print(f'\n=== Performance run {i}/{a.runs} ===', flush=True)
        subprocess.run([str(ROOT/'bin'/a.version), *opts, '--out', str(run), '--no-ray-output'], env=env, check=True)
        row = read_run(run/'run_stats.csv')
        if row['build'] != 'performance' or int(row['threads']) != a.threads:
            raise RuntimeError('Unexpected build or actual thread count')
        rows.append({'run': i, **row})
        write_csv(out/'benchmark.csv', rows)
    # Keep profile times separate: never use them in the speedup calculation.
    if not a.skip_profile:
        print('\n=== Profiling / validation run ===', flush=True)
        subprocess.run([str(ROOT/'bin'/(a.version+'_profile')), *opts, '--out', str(out/'profile')], env=env, check=True)
        prof = read_run(out/'profile'/'run_stats.csv')
        check_fields = ('version','method','width','height','stride','rays','threads','max_steps','state_bytes','h','rtol','atol','h_initial','h_min','h_max','captured','escaped','max_steps_rays','invalid_init','nan_inf','step_failure')
        if prof['build'] != 'profile' or any(prof[k] != r[k] for k in check_fields for r in rows):
            raise RuntimeError('Profile and performance configurations or result counts differ')
    times = [float(r['compute_s']) for r in rows]
    summary = {'version': a.version, 'method': rows[0]['method'], 'runs': len(times),
               'threads': a.threads, 'rays': rows[0]['rays'], 'median_s': statistics.median(times),
               'mean_s': statistics.mean(times), 'std_s': statistics.stdev(times) if len(times) > 1 else '',
               'omp_proc_bind': env['OMP_PROC_BIND'], 'omp_places': env['OMP_PLACES']}
    write_csv(out/'benchmark_summary.csv', [summary])
    print('\n=== Benchmark summary ===')
    for k, v in summary.items():
        print(f'{k}: {v}')
    print(f'Files: {out}')


if __name__ == '__main__':
    main()

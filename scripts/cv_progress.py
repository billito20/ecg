"""Terminal progress bars for the CNN cross-validation runs (reads logs/cv_cnn_*.log).

  python scripts/cv_progress.py            # print once
  python scripts/cv_progress.py --watch 30 # refresh every 30 s (Ctrl+C to stop)
  python scripts/cv_progress.py --phase3   # phase-3 runs
"""
import argparse
import os
import re
import time

import _bootstrap  # noqa: F401

from ecgml.common import REPORTS, ROOT, load_config

WIDTH = 30


def bar(done, total):
    filled = int(WIDTH * done / total) if total else 0
    return '[' + '#' * filled + '-' * (WIDTH - filled) + f'] {100 * done / total:5.1f}%'


def snapshot(phase3=False):
    cv = load_config('cv')
    if phase3:
        from run_phase3 import experiments
        p3 = load_config('phase3')
        names = [n for n, s in experiments(p3).items() if s['model'] == 'cnn']
        epochs_per_fold, log_glob, report_dir = p3['cnn_fixed_epochs'], 'phase3_cnn_gpu_*.log', REPORTS / 'phase3' / 'cv'
    else:
        names = [n for n, s in cv['experiments'].items() if s['model'] == 'cnn']
        epochs_per_fold, log_glob, report_dir = cv['cnn_fixed_epochs'], 'cv_cnn_*.log', REPORTS / 'cv'
    total_per_exp = cv['k_folds'] * epochs_per_fold
    epochs, seconds, fold = {n: 0 for n in names}, {n: [] for n in names}, {n: 0 for n in names}
    pattern = re.compile(r'^\[(?P<name>[^\]]+)\] (?:epoch (?P<e>\d+) .*?seconds (?P<s>[\d.]+)|fold (?P<f>\d+)/)')
    for log in sorted((ROOT / 'logs').glob(log_glob)):
        for line in log.read_text(encoding='utf-8', errors='replace').splitlines():
            m = pattern.match(line)
            if not m or m['name'] not in epochs:
                continue
            if m['e']:
                epochs[m['name']] += 1
                seconds[m['name']].append(float(m['s']))
            elif m['f']:
                fold[m['name']] = int(m['f'])
    rows, remaining, done_all = [], 0.0, 0
    all_secs = [s for v in seconds.values() for s in v]
    default_sec = sum(all_secs) / len(all_secs) if all_secs else 18.0
    for n in names:
        finished = (report_dir / n / 'metrics.json').exists()
        done = total_per_exp if finished else min(epochs[n], total_per_exp)
        sec = sum(seconds[n]) / len(seconds[n]) if seconds[n] else default_sec
        remaining += (total_per_exp - done) * sec
        done_all += done
        state = 'done' if finished else (f'fold {fold[n]}/{cv["k_folds"]}' if epochs[n] else 'queued')
        rows.append(f'{n:24s} {bar(done, total_per_exp)}  {state}')
    total = total_per_exp * len(names)
    unfinished = sum(1 for r in rows if not r.endswith('done'))
    parallel = max(1, min(3, unfinished))  # up to 3 processes run side by side
    eta_min = remaining / parallel / 60
    rows.append('')
    rows.append(f'{"ALL CNN EXPERIMENTS":24s} {bar(done_all, total)}  {done_all}/{total} epochs, '
                f'~{eta_min:.0f} min left (rough estimate)')
    return '\n'.join(rows), done_all == total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--watch', type=float, default=0, help='refresh interval in seconds')
    parser.add_argument('--phase3', action='store_true', help='show the phase-3 CNN runs')
    args = parser.parse_args()
    while True:
        text, finished = snapshot(args.phase3)
        if args.watch:
            os.system('cls' if os.name == 'nt' else 'clear')
            print(time.strftime('%H:%M:%S'), '- CNN cross-validation progress (Ctrl+C to stop)\n')
        print(text, flush=True)
        if not args.watch or finished:
            break
        time.sleep(args.watch)


if __name__ == '__main__':
    main()

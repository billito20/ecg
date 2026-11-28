"""Characterise each duplicate/same-subject flag of phase9_audit.py: longest shared RR run, agreement, RR variability.
Diagnostic only (Amendment 1); it does not change the selection."""
import sys, json
sys.path.insert(0, r'E:\ecg\phase9\scripts')
import numpy as np
from p9common import load, PHASE9, save_json
from ecgml import p8qrs as Q
m = json.load(open(PHASE9/'results'/'SELECTION_MANIFEST.json'))
cache = {}
def rr(r):
    if r not in cache:
        x = load(r, 0)[0]; cache[r] = np.diff(Q.detect_qrs(x)[0]) * 1000 / Q.FS
    return cache[r]
out = []
for kind, a, b in m['duplicate_flags_svdb']:
    A, Bv = rr(a), rr(b)
    best = (0, None, None, None)
    # longest run within 8 ms over all alignments (diagonal scan)
    for off in range(-len(Bv) + 1, len(A)):
        i0, j0 = max(off, 0), max(-off, 0)
        n = min(len(A) - i0, len(Bv) - j0)
        if n < 20: continue
        ok = np.abs(A[i0:i0+n] - Bv[j0:j0+n]) <= 8
        # longest true run
        d = np.diff(np.r_[0, ok.astype(int), 0]); s = np.where(d == 1)[0]; e = np.where(d == -1)[0]
        if len(s):
            k = np.argmax(e - s); L = e[k] - s[k]
            if L > best[0]:
                seg = slice(s[k], e[k])
                best = (int(L), float(np.mean(np.abs(A[i0:i0+n][seg] - Bv[j0:j0+n][seg]))), float(np.std(A[i0:i0+n][seg])), float(np.median(A[i0:i0+n][seg])))
    out.append({'flag': kind, 'a': a, 'b': b, 'longest_run_intervals': best[0], 'mean_abs_diff_ms': best[1], 'rr_sd_in_run_ms': best[2], 'median_rr_ms': best[3]})
    print(out[-1], flush=True)
save_json(PHASE9/'results'/'DUPLICATE_FLAG_DIAGNOSTIC.json', out)

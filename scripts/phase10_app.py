"""Export reference fixtures or stream ECG, rhythm, PVC alerts and HRV as JSON Lines."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from time import monotonic

import _bootstrap  # noqa: F401
import numpy as np
import torch

from ecgml.common import ROOT
from ecgml.phase10.alerts import Alerts
from ecgml.phase10.frontend import FS, RHYTHM_STEP
from ecgml.phase10.hrv import WINDOW_S, heart_rate, measurements, unavailable
from ecgml.phase10.models import load_release
from ecgml.phase10.reference import PVC_SYMBOLS, RHYTHMS, load_reference, mitdb_split
from ecgml.phase10.stream import Stream, sample_packet, session

CLIPS = [('NSR', '122', 330), ('PVC', '106', 65), ('AFib', '201', 30)]
LICENSE = 'https://physionet.org/content/mitdb/1.0.0/'


def reference_fixture():
    for scenario, name, start_s in CLIPS:
        data = load_reference('mitdb', name)
        start = start_s * FS
        end = start + 30 * FS
        source = {'mode': 'reference', 'dataset': 'MIT-BIH Arrhythmia Database v1.0.0',
                  'record': name, 'record_start_sample': start, 'lead': 'MLII',
                  'scenario': scenario, 'citation': 'Moody and Mark (2005), DOI 10.13026/C2F305',
                  'data_license': 'Open Data Commons Attribution License v1.0', 'source_url': LICENSE}
        yield session(source)
        alerts = Alerts()
        for first in range(start, end, FS):
            last = first + FS
            yield sample_packet(first - start, data.mv[first:last], np.zeros(FS, dtype=bool))
            for peak, symbol in zip(data.beat, data.symbols):
                if first <= peak < last:
                    pvc = symbol in PVC_SYMBOLS
                    yield {'type': 'beat', 'peak_sample': int(peak - start), 'available_sample': int(peak - start),
                           'label': 'PVC' if pvc else None, 'status': 'reference'}
                    if pvc and alerts.pvc(int(peak)):
                        yield {'type': 'alert', 'sample': int(peak - start), 'peak_sample': int(peak - start),
                               'label': 'PVC', 'state': 'occurrence'}
            if (last - start) % RHYTHM_STEP:
                continue
            code = int(data.rhythm_windows(first, last))
            rhythm = RHYTHMS[code] if 0 <= code < 2 else None
            heart_mask = (data.beat >= last - 10 * FS) & (data.beat < last)
            hrv_start = last - WINDOW_S * FS
            hrv = unavailable('warming_up' if hrv_start < 0 else 'not_nsr')
            if hrv_start >= 0 and data.rhythm_windows(hrv_start, last) == 0:
                has_markers = ((data.quality_markers >= hrv_start) & (data.quality_markers < last)).any()
                interval = (data.beat >= hrv_start) & (data.beat < last)
                hrv = unavailable('quality_unavailable') if has_markers else measurements(
                    data.beat[interval], data.symbols[interval] == 'N')
            yield {'type': 'status', 'sample': last - start, 'rhythm': rhythm, 'signal_quality': 'reference',
                   'heart_rate_bpm': heart_rate(data.beat[heart_mask]), 'hrv': hrv}
            alert = alerts.rhythm(rhythm)
            if alert:
                yield {'type': 'alert', 'sample': last - start, 'label': 'AFib', 'state': alert}


def replay(record, seconds, models, threshold):
    split = mitdb_split()
    if record not in split['train'] + split['validation']:
        raise ValueError('App replay uses development records only')
    rec = load_reference('mitdb', record)
    x = rec.mv[:round(seconds * FS)] if seconds else rec.mv
    yield session({'mode': 'replay', 'dataset': 'MIT-BIH Arrhythmia Database v1.0.0',
                   'record': record, 'lead': 'MLII', 'source_url': LICENSE})
    stream = Stream(models, threshold)
    for first in range(0, len(x), FS // 2):
        yield from stream.feed(x[first:first+FS//2])


def serial_stream(port, seconds, models, threshold):
    import serial

    stream = None
    last = None
    x, off = [], []
    with serial.Serial(port, 921600, timeout=1) as connection:
        start = monotonic()
        while not seconds or monotonic() - start < seconds:
            line = connection.readline()
            if line.startswith(b'#'):
                continue
            try:
                seq, mv, lead_off = line.decode('ascii').strip().split(',')
                seq, mv = int(seq), float(mv)
                if seq < 0 or lead_off not in ('0', '1'):
                    raise ValueError('Invalid serial ECG sample')
            except (ValueError, UnicodeDecodeError):
                if stream is not None:
                    if x:
                        yield from stream.feed(x, off)
                    yield {'type': 'stream_state', 'state': 'disconnected' if not line else 'invalid_sample',
                           'sample': last + 1}
                    stream, x, off = None, [], []
                continue
            if stream is not None and last + 1 != seq:
                if x:
                    yield from stream.feed(x, off)
                yield {'type': 'stream_state', 'state': 'sequence_gap', 'sample': last + 1, 'next_sample': seq}
                stream, x, off = None, [], []
            if stream is None:
                yield session({'mode': 'serial', 'port': port}, first_sample=seq)
                stream = Stream(models, threshold, first_sample=seq)
            last = seq
            x.append(mv)
            off.append(lead_off == '1')
            if len(x) == FS // 4:
                yield from stream.feed(x, off)
                x, off = [], []
        if x:
            yield from stream.feed(x, off)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--reference', action='store_true')
    source.add_argument('--record')
    source.add_argument('--serial')
    parser.add_argument('--seconds', type=float, default=370, help='Use 0 for the full recording or continuous serial')
    parser.add_argument('--out', type=Path, help='Default is stdout')
    parser.add_argument('--models', type=Path, default=ROOT / 'phase10' / 'models')
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds < 0:
        parser.error('--seconds must be nonnegative and finite')
    if args.reference:
        packets = reference_fixture()
    else:
        torch.set_num_threads(1)
        models, threshold = load_release(args.models)
        packets = (replay(args.record, args.seconds, models, threshold) if args.record else
                   serial_stream(args.serial, args.seconds, models, threshold))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', encoding='utf-8') if args.out else nullcontext(sys.stdout) as stream:
        for packet in packets:
            print(json.dumps(packet, separators=(',', ':'), allow_nan=False), file=stream, flush=True)


if __name__ == '__main__':
    main()

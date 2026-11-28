"""Strict JSON-lines contract validator; serial acquisition stub, not live ML."""
import argparse
import json
import math
from .core import CFG

def validate_packet(packet, previous_timestamp=None):
    required={'timestamp_s','sample_value','sampling_rate_hz','signal_type','units','lead'}
    if not required.issubset(packet):
        raise ValueError(f'Missing fields: {sorted(required-set(packet))}')
    if packet['signal_type']!='ECG':
        raise ValueError('Only ECG supported. Optical PPG is rejected.')
    if packet['units']!='mV' or packet['lead']!='MLII':
        raise ValueError('Expected calibrated mV and MLII; raw ADC counts or other leads are unsupported')
    if packet['sampling_rate_hz']!=CFG['fs']:
        raise ValueError('Requires 360Hz; implement and validate causal rate conversion before live use')
    for key in ['timestamp_s','sample_value']:
        if isinstance(packet[key],bool) or not isinstance(packet[key],(int,float)) or not math.isfinite(packet[key]):
            raise ValueError(f'{key} must be a finite number')
    if packet['timestamp_s']<0:
        raise ValueError('Timestamp must be nonnegative')
    if previous_timestamp is not None:
        dt=packet['timestamp_s']-previous_timestamp
        if abs(dt-1/CFG['fs']) > .25/CFG['fs']:
            raise ValueError('Nonmonotonic timestamp, gap, or excessive jitter; reset causal state and warm up again')
    if previous_timestamp is not None:
        interval=packet['timestamp_s']-previous_timestamp
        if not .5/360<=interval<=1.5/360:
            raise ValueError('Nonmonotonic timestamp, gap, or sampling jitter: reset stream state')
    return packet

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port',required=True);p.add_argument('--baud',type=int,default=115200)
    args=p.parse_args()
    import serial
    previous=None
    with serial.Serial(args.port,args.baud,timeout=2) as connection:
        print('Contract validation only. No live ML predictions or hardware validation.',flush=True)
        while True:
            line=connection.readline()
            if not line:
                continue
            try:
                packet=validate_packet(json.loads(line),previous)
                previous=packet['timestamp_s']
            except (ValueError,TypeError) as exc:
                previous=None
                print(f'REJECTED; stream reset required: {exc}',flush=True)

if __name__=='__main__':
    main()

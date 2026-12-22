"""Checks that the ESP32 firmware output matches the serial JSON-lines contract in HARDWARE.md.

These tests do not need hardware or the MIT-BIH data. They read the firmware source and a short
verbatim capture of its serial output from the Cirkit Designer ESP32 simulation (SIMULATE_ECG=1).
"""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ecg.core import CFG  # noqa: E402
from ecg.serial_adapter import validate_packet  # noqa: E402

FIRMWARE = ROOT / 'firmware' / 'smart_ecg_monitor' / 'smart_ecg_monitor.ino'
CAPTURE = ROOT / 'firmware' / 'sim_capture_cirkit.ndjson'


@pytest.fixture(scope='module')
def source():
    return FIRMWARE.read_text(encoding='utf-8')


def test_firmware_sampling_rate_matches_model(source):
    match = re.search(r'const\s+int\s+FS_HZ\s*=\s*(\d+)\s*;', source)
    assert match, 'FS_HZ not found in firmware'
    assert int(match.group(1)) == CFG['fs']


def test_firmware_packet_template_has_contract_fields(source):
    template = re.search(r'"\{\\"timestamp_s.*?\\n"', source, re.S)
    assert template, 'JSON snprintf template not found'
    text = template.group(0)
    for field in ['timestamp_s', 'sample_value', 'sampling_rate_hz', 'signal_type', 'units', 'lead']:
        assert f'\\"{field}\\"' in text
    for literal in ['\\"ECG\\"', '\\"mV\\"', '\\"MLII\\"']:
        assert literal in text


def test_firmware_repo_default_reads_real_sensor(source):
    assert re.search(r'#define\s+SIMULATE_ECG\s+0\b', source), 'repo default must read the AD8232, not the synthetic ECG'
    assert re.search(r'#define\s+SERIAL_JSON\s+1\b', source)


def test_firmware_baud_fits_360_json_lines_per_second(source):
    baud = int(re.search(r'#define\s+SERIAL_BAUD\s+(\d+)', source).group(1))
    longest_line = len('{"timestamp_s":99999.999999,"sample_value":-9.9999,"sampling_rate_hz":360,'
                       '"signal_type":"ECG","units":"mV","lead":"MLII"}\n')
    bytes_per_second = baud / 10  # 8N1
    assert longest_line * CFG['fs'] < 0.8 * bytes_per_second


def test_simulated_capture_passes_serial_adapter():
    lines = CAPTURE.read_text(encoding='utf-8').splitlines()
    assert len(lines) >= 5
    previous = None
    for line in lines:
        packet = validate_packet(json.loads(line), previous)
        previous = packet['timestamp_s']
    peak = max(json.loads(line)['sample_value'] for line in lines)
    assert 0.5 < peak < 5.0, 'R-peak should be a plausible input-referred mV amplitude'


def _pin_block(source, target):
    match = re.search(r'#(?:el)?if defined\(CONFIG_IDF_TARGET_' + target + r'\)(.*?)#(?:elif|else)', source, re.S)
    assert match, f'no pin block for {target}'
    return {name: int(value) for name, value in re.findall(r'#define\s+(\w+_PIN|LO_PLUS|LO_MINUS)\s+(\d+)', match.group(1))}


def test_firmware_supports_esp32_and_esp32s3(source):
    for target in ('ESP32S3', 'ESP32'):
        pins = _pin_block(source, target)
        assert set(pins) == {'ECG_PIN', 'LO_PLUS', 'LO_MINUS', 'BUZZER_PIN'}
        assert len(set(pins.values())) == len(pins), f'{target}: two signals share a pin'


def test_esp32s3_octal_psram_pins_are_safe(source):
    """Valid for N16R8 and N8R8 (octal PSRAM) boards."""
    pins = _pin_block(source, 'ESP32S3')
    octal_psram_and_flash = set(range(26, 33)) | {35, 36, 37}
    usb, uart0, rgb_led = {19, 20}, {43, 44}, {48}
    forbidden = octal_psram_and_flash | usb | uart0 | rgb_led | {0, 3, 45}
    assert not (set(pins.values()) & forbidden), f'ESP32-S3 uses a reserved pin: {set(pins.values()) & forbidden}'
    # GPIO46 (strapping, default LOW) is only acceptable as the buzzer output, which pulls it low via the buzzer.
    others = {k: v for k, v in pins.items() if k != 'BUZZER_PIN'}
    assert 46 not in others.values(), 'GPIO46 is a strapping pin: only the buzzer output may use it'
    assert 1 <= pins['ECG_PIN'] <= 10, 'ECG must be on an ADC1 pin (GPIO1-10) so it still works with Wi-Fi/BLE on'


def test_firmware_has_no_display_dependency(source):
    """The team build has no display: the sketch must not need any display library or I2C bus."""
    for token in ('Adafruit', 'SSD1306', 'Wire.h', 'display.'):
        assert token not in source, f'display code left in the sketch: {token}'
    setup = source.split('void setup()')[1].split('void loop()')[0]
    assert 'while (true)' not in setup, 'setup() must never halt'

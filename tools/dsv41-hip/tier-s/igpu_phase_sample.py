#!/usr/bin/env python3
"""Sample one explicitly identified, host-local iGPU via sysfs; emit JSONL to stdout."""
import argparse
import json
import math
from pathlib import Path
import re
import stat
import time

BDF = re.compile(r'[0-9a-f]{4}:[0-9a-f]{2}:[0-1][0-9a-f]\.[0-7]', re.ASCII)
RUN = re.compile(r'[A-Za-z0-9_-]{1,32}', re.ASCII)
CLOCK = re.compile(r'[0-9]+:\s*([0-9]+)\s*MHz\s*\*', re.ASCII | re.IGNORECASE)
HWMON = {
    'temp1_millic': 'temp1_input',
    'power1_average_uw': 'power1_average',
    'power1_input_uw': 'power1_input',
    'power1_cap_uw': 'power1_cap',
    'power1_cap_min_uw': 'power1_cap_min',
    'power1_cap_max_uw': 'power1_cap_max',
}


class Unavailable(ValueError):
    pass


def confined(path: Path, parent: Path) -> Path:
    try:
        resolved = path.resolve(strict=True)
    except FileNotFoundError as exc:
        raise Unavailable('missing') from exc
    except (OSError, RuntimeError) as exc:
        raise Unavailable('unreadable') from exc
    if not resolved.is_relative_to(parent):
        raise Unavailable('outside_device')
    return resolved


def read_attr(path: Path, parent: Path) -> str:
    target = confined(path, parent)
    try:
        if not stat.S_ISREG(target.stat().st_mode):
            raise Unavailable('not_attribute')
        with target.open('r', encoding='ascii') as f:
            value = f.read(4097)
    except OSError as exc:
        raise Unavailable('unreadable') from exc
    except UnicodeError as exc:
        raise Unavailable('invalid') from exc
    if len(value) > 4096:
        raise Unavailable('invalid')
    return value.strip()


def active_mhz(value: str) -> int:
    active = [line.strip() for line in value.splitlines() if '*' in line]
    match = CLOCK.fullmatch(active[0]) if len(active) == 1 else None
    if match is None or len(match[1]) > 10:
        raise Unavailable('invalid')
    return int(match[1])


def hwmon_int(value: str) -> int:
    if not re.fullmatch(r'-?[0-9]{1,18}', value, re.ASCII):
        raise Unavailable('invalid')
    return int(value)


def select_device(root: Path, bdf: str) -> Path:
    try:
        device = confined(root / 'bus/pci/devices' / bdf, root)
        driver = confined(device / 'driver', root)
        if (device.name == bdf and driver == root / 'bus/pci/drivers/amdgpu'
                and read_attr(device / 'vendor', device) == '0x1002'
                and read_attr(device / 'device', device) == '0x1586'  # Strix Halo iGPU, not the helper card
                and re.fullmatch(r'0x03[0-9a-f]{4}', read_attr(device / 'class', device))):
            return device
    except Unavailable:
        pass
    raise Unavailable(f'{bdf} is not a Strix Halo iGPU bound to amdgpu')


def select_hwmon(device: Path) -> Path:
    candidates = []
    for path in confined(device / 'hwmon', device).glob('hwmon[0-9]*'):
        try:
            path = confined(path, device)
            if read_attr(path / 'name', device) == 'amdgpu':
                candidates.append(path)
        except Unavailable:
            continue
    if len(candidates) != 1:
        raise Unavailable('ambiguous_hwmon' if candidates else 'no_amdgpu_hwmon')
    return candidates[0]


def sample(device: Path) -> tuple[dict, dict]:
    metrics, unavailable = {}, {}

    def metric(key, path, convert):
        try:
            metrics[key] = convert(read_attr(path, device))
        except Unavailable as exc:
            metrics[key], unavailable[key] = None, str(exc)

    for name in ('sclk', 'mclk'):
        metric(f'{name}_mhz', device / f'pp_dpm_{name}', active_mhz)
    try:
        hwmon = select_hwmon(device)
    except Unavailable as exc:
        for key in HWMON:
            metrics[key], unavailable[key] = None, str(exc)
    else:
        for key, name in HWMON.items():
            metric(key, hwmon / name, hwmon_int)
    return metrics, unavailable


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bdf', required=True, help='verified local iGPU PCI domain:bus:device.function')
    parser.add_argument('--rank', required=True, type=int, choices=(0, 1))
    parser.add_argument('--run', required=True, help='same run label as TF_DS_RANK_PHASE_RUN')
    parser.add_argument('--samples', type=int, default=60, help='number of samples (1–3600)')
    parser.add_argument('--interval', type=float, default=1.0, help='seconds between samples (1–60)')
    parser.add_argument('--sysfs-root', type=Path, default=Path('/sys'), help='override /sys for offline fixtures')
    args = parser.parse_args()
    if not BDF.fullmatch(args.bdf) or not RUN.fullmatch(args.run):
        parser.error('expected a canonical lowercase full PCI BDF and 1–32 run label characters [A-Za-z0-9_-]')
    if not 1 <= args.samples <= 3600 or not math.isfinite(args.interval) or not 1 <= args.interval <= 60:
        parser.error('--samples must be 1–3600 and --interval 1–60 seconds')
    try:
        device = select_device(args.sysfs_root.resolve(), args.bdf)
    except Unavailable as exc:
        parser.error(str(exc))
    for index in range(args.samples):
        wall, start = time.time_ns(), time.monotonic_ns()
        metrics, unavailable = sample(device)
        print(json.dumps(dict(schema='dsv41_igpu_v1', bdf=args.bdf, rank=args.rank, run=args.run, sample=index,
                              host_realtime_ns=wall, host_monotonic_ns=start, host_monotonic_end_ns=time.monotonic_ns(),
                              metrics=metrics, unavailable=unavailable)), flush=True)
        if index + 1 < args.samples:
            time.sleep(args.interval)


if __name__ == '__main__':
    main()

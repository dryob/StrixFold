from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest


class SamplerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.bdf = '0000:aa:00.0'  # synthetic
        self.device = self.root / 'devices' / self.bdf
        self.hwmon = self.device / 'hwmon/hwmon7'
        self.hwmon.mkdir(parents=True)
        pci = self.root / 'bus/pci/devices'
        pci.mkdir(parents=True)
        (pci / self.bdf).symlink_to(self.device)
        self.put('vendor', '0x1002\n')
        self.put('device', '0x1586\n')
        self.put('class', '0x030000\n')
        driver = self.root / 'bus/pci/drivers/amdgpu'
        driver.mkdir(parents=True)
        (self.device / 'driver').symlink_to(driver)
        self.put('hwmon/hwmon7/name', 'amdgpu\n')

    def put(self, path, text):
        (self.device / path).write_text(text, encoding='ascii')

    def cli(self, bdf=None, *, include_root=True):
        return subprocess.run([
            sys.executable, '-B', str(Path(__file__).with_name('igpu_phase_sample.py')),
            *(['--sysfs-root', str(self.root)] if include_root else []), '--bdf', bdf or self.bdf,
            '--run', 'fixture', '--rank', '1', '--samples', '1',
        ], capture_output=True, text=True, timeout=5)

    def test_fixture_root_is_required(self):
        result = self.cli(include_root=False)
        self.assertEqual(2, result.returncode)
        self.assertIn('--sysfs-root', result.stderr)
        self.assertEqual('', result.stdout)

    def test_reads_selected_device_and_marks_missing_or_invalid(self):
        self.put('pp_dpm_sclk', '0: 100Mhz\n1: 500Mhz *\n2: 900Mhz\n')
        self.put('pp_dpm_mclk', '0: 400Mhz\n')
        self.put('hwmon/hwmon7/temp1_input', '45000\n')
        self.put('hwmon/hwmon7/power1_average', '12000000\n')
        self.put('hwmon/hwmon7/power1_cap', '24000000\n')
        self.put('hwmon/hwmon7/power1_cap_max', 'not-a-number\n')
        result = self.cli()
        self.assertEqual(0, result.returncode, result.stderr)
        row = json.loads(result.stdout)
        self.assertEqual((self.bdf, 'fixture', 1), (row['bdf'], row['run'], row['rank']))
        self.assertGreater(row['host_realtime_ns'], 0)
        self.assertLessEqual(row['host_monotonic_ns'], row['host_monotonic_end_ns'])
        self.assertEqual(500, row['metrics']['sclk_mhz'])
        self.assertEqual(45000, row['metrics']['temp1_millic'])
        self.assertEqual(12000000, row['metrics']['power1_average_uw'])
        self.assertEqual(24000000, row['metrics']['power1_cap_uw'])
        for key, reason in [('mclk_mhz', 'invalid'), ('power1_cap_min_uw', 'missing'),
                            ('power1_cap_max_uw', 'invalid')]:
            self.assertIsNone(row['metrics'][key])
            self.assertEqual(reason, row['unavailable'][key])

    def test_no_fallback_or_escape_from_selected_pci_device(self):
        result = self.cli('0000:bb:00.0')
        self.assertEqual(2, result.returncode)
        self.assertIn('not a Strix Halo iGPU bound to amdgpu', result.stderr)
        self.assertEqual('', result.stdout)
        self.put('device', '0xffff\n')  # AMD display device, but not the Strix Halo iGPU
        result = self.cli()
        self.assertEqual(2, result.returncode)
        self.assertIn('not a Strix Halo iGPU bound to amdgpu', result.stderr)
        self.put('device', '0x1586\n')
        outside = self.root / 'other-device-sclk'
        outside.write_text('0: 999Mhz *\n')
        (self.device / 'pp_dpm_sclk').symlink_to(outside)
        result = self.cli()
        self.assertEqual(0, result.returncode, result.stderr)
        row = json.loads(result.stdout)
        self.assertIsNone(row['metrics']['sclk_mhz'])
        self.assertEqual('outside_device', row['unavailable']['sclk_mhz'])

    def test_dpm_parser_rejects_ambiguous_active_clock(self):
        self.put('pp_dpm_mclk', '0: 400Mhz *\n1: 500Mhz *\n')
        result = self.cli()
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual('invalid', json.loads(result.stdout)['unavailable']['mclk_mhz'])

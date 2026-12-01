#!/usr/bin/env python3
"""Exercise VFIO preflight without any device access or sysfs writes."""
import importlib.util
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('vfio_runner', ROOT / 'tools/vm/run_vfio_guest.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
BDF = '0000:ee:00.0'


class ClientPreflight(unittest.TestCase):
    def run_binding(self, result, driver='nvidia'):
        with patch.object(Path, 'exists', return_value=True), \
             patch.object(Path, 'iterdir', return_value=iter([Path(BDF)])), \
             patch.object(Path, 'resolve', return_value=Path('/fake') / driver), \
             patch.object(Path, 'glob', return_value=iter([Path('/dev/nvidia0')])), \
             patch.object(Path, 'is_dir', return_value=False), \
             patch.object(runner.os, 'geteuid', return_value=0), \
             patch.object(runner.subprocess, 'run', return_value=result) as query, \
             patch.object(runner, 'sh') as commands:
            try:
                runner.ensure_vfio_bound(BDF)
            except RuntimeError:
                commands.assert_not_called()
                raise
            return query, commands

    def test_busy_device_is_refused_before_any_sysfs_write(self):
        with self.assertRaisesRegex(RuntimeError, 'clients are still active'):
            self.run_binding(subprocess.CompletedProcess([], 0, '1234', 'fixture client'))

    def test_unknown_state_is_refused_before_any_sysfs_write(self):
        for code, message in ((1, 'permission denied'), (2, 'query failed')):
            with self.subTest(code=code), self.assertRaises(RuntimeError):
                self.run_binding(subprocess.CompletedProcess([], code, '', message))

    def test_clear_device_continues_to_existing_binding_steps(self):
        query, commands = self.run_binding(subprocess.CompletedProcess([], 1, '', ''))
        query.assert_called_once()
        self.assertEqual(commands.call_count, 3)
        self.assertIn('/nvidia/unbind', commands.call_args_list[0].args[0])

    def test_already_bound_device_needs_no_query_or_writes(self):
        query, commands = self.run_binding(None, driver='vfio-pci')
        query.assert_not_called()
        commands.assert_not_called()

    def test_missing_query_tool_refuses(self):
        with patch.object(Path, 'glob', return_value=iter([Path('/dev/nvidia0')])), \
             patch.object(Path, 'is_dir', return_value=False), \
             patch.object(runner.subprocess, 'run', side_effect=FileNotFoundError):
            with self.assertRaisesRegex(RuntimeError, 'check'):
                runner.refuse_nvidia_clients()

    @unittest.skipUnless(shutil.which('fuser'), 'fuser is needed for the real file-holder check')
    def test_real_fuser_detects_open_file_then_accepts_closed_file(self):
        # An ordinary temporary file replaces /dev/nvidia0; no GPU is queried.
        with tempfile.TemporaryDirectory() as directory:
            node = Path(directory) / 'nvidia0'
            node.write_text('fixture')
            with patch.object(Path, 'glob', side_effect=lambda *args: iter([node])), \
                 patch.object(runner.os, 'geteuid', return_value=0):
                with node.open() as held:
                    with self.assertRaisesRegex(RuntimeError, 'clients are still active'):
                        runner.refuse_nvidia_clients()
                    self.assertFalse(held.closed)
                runner.refuse_nvidia_clients()


if __name__ == '__main__':
    unittest.main()

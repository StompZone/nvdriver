#!/usr/bin/env python3
"""Run the real first-open script with all device/process I/O replaced by fixtures."""
import contextlib
import errno
import io
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'tools/run_hardware_first_open.py'
sys.path.insert(0, str(ROOT / 'tools'))


class FirstOpenVerdict(unittest.TestCase):
    def exercise(self, runtime=False, open_errno=None, restore_error=False, inventory=True):
        # No real child process, device open, sysfs access or file write is allowed.
        state = {'loaded': False, 'logs': 0, 'calls': [], 'report': None}
        node = Path('/dev/nvidia-rs-0000:ee:00.0')
        link = Path('/sys/bus/pci/devices/0000:ee:00.0/driver')
        resolve = Path.resolve
        def fake_resolve(path, *args, **kwargs):
            if path == link:
                return Path('/fake/nvidia_rs' if state['loaded'] else '/fake/nvidia')
            return resolve(path, *args, **kwargs)
        def read_text(path, *args, **kwargs):
            if str(path) == '/proc/driver/nvidia/version':
                return 'fixture stock version'
            if str(path) == '/sys/module/nvidia_rs/parameters/runtime_engines':
                return 'Y\n' if runtime else 'N\n'
            raise AssertionError(f'unexpected read: {path}')
        def read_bytes(path):
            self.assertEqual(path, ROOT / 'kernel-open/nvidia_rs.ko')
            return b'fixture module'
        def write_text(path, text, *args, **kwargs):
            self.assertEqual(path, ROOT / 'reports/hardware-first-open-fixture.json')
            state['report'] = json.loads(text)
            return len(text)
        def run(command, **kwargs):
            command = list(command)
            state['calls'].append(command)
            output = ''; rc = 0
            if command[0] == 'modinfo':
                output = 'runtime_engines:runtime (bool)\n'
            elif command[0] == 'dmesg':
                state['logs'] += 1
                if state['logs'] > 1 and inventory:
                    output = 'nvidia_rs inventory 000a00 140000a1\n'
            elif command[0] == 'insmod':
                state['loaded'] = True
            elif command == ['rmmod', 'nvidia_rs']:
                state['loaded'] = False
            elif command[:2] == ['/usr/bin/python3', str(ROOT / 'tools/gpu_binding.py')]:
                self.assertIn(command[2], ('release', 'restore'))
                rc = int(restore_error and command[2] == 'restore')
                output = '{}'
            else:
                raise AssertionError(f'unexpected command: {command}')
            return subprocess.CompletedProcess(command, rc, output, '')
        def open_device(path, flags):
            self.assertEqual(path, node)
            if open_errno is not None:
                raise OSError(open_errno, 'fixture error')
            return 12345
        argv = [str(SCRIPT), '--pci', '0000:ee:00.0', '--confirm', '0000:ee:00.0', '--label', 'fixture']
        if runtime:
            argv += ['--module-param', 'runtime_engines=1']
        with contextlib.ExitStack() as stack:
            for target, replacement in (
                ('sys.argv', argv), ('os.geteuid', lambda: 0), ('subprocess.run', run),
                ('os.open', open_device), ('os.close', lambda fd: self.assertEqual(fd, 12345)),
                ('pathlib.Path.read_text', read_text), ('pathlib.Path.read_bytes', read_bytes),
                ('pathlib.Path.write_text', write_text), ('pathlib.Path.write_bytes', lambda *a: self.fail('unexpected write')),
                ('pathlib.Path.exists', lambda path: path in (node, link)), ('pathlib.Path.resolve', fake_resolve),
            ):
                stack.enter_context(patch(target, replacement))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            with self.assertRaises(SystemExit) as result:
                runpy.run_path(str(SCRIPT), run_name='__main__')
        self.assertIsNotNone(state['report'])
        self.assertIn(['rmmod', 'nvidia_rs'], state['calls'])
        self.assertEqual(state['calls'][-2][2], 'restore')
        self.assertEqual(result.exception.code, 0 if state['report']['passed'] else 1)
        return state['report']

    def test_runtime_success_is_not_a_failure(self):
        self.assertTrue(self.exercise(runtime=True)['passed'])

    def test_runtime_refusal_is_not_success(self):
        self.assertFalse(self.exercise(runtime=True, open_errno=errno.EOPNOTSUPP)['passed'])

    def test_diagnostic_mode_still_expects_refusal(self):
        self.assertTrue(self.exercise(open_errno=errno.EOPNOTSUPP)['passed'])
        self.assertFalse(self.exercise()['passed'])

    def test_other_errors_restore_and_fail(self):
        for runtime in (False, True):
            self.assertFalse(self.exercise(runtime=runtime, open_errno=errno.EIO)['passed'])

    def test_runtime_success_does_not_bypass_other_gates(self):
        self.assertFalse(self.exercise(runtime=True, restore_error=True)['passed'])
        self.assertFalse(self.exercise(runtime=True, inventory=False)['passed'])


if __name__ == '__main__':
    unittest.main()

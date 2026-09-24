import importlib
import tempfile
import unittest
from pathlib import Path


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('timeline_v2.fixed_memory.runtime'),
                             'runtime identity guard is missing')
        self.m = importlib.import_module('timeline_v2.fixed_memory.runtime')

    def test_runtime_version_or_code_drift_cannot_resume(self):
        with tempfile.TemporaryDirectory() as d:
            identity = dict(versions={'chronos': '1'}, file_pins={'code.py': 'a'*64})
            self.m.bind_runtime(d, identity)
            self.m.bind_runtime(d, identity)
            for changed in (dict(versions={'chronos': '2'}, file_pins=identity['file_pins']),
                            dict(versions=identity['versions'], file_pins={'code.py': 'b'*64})):
                with self.assertRaisesRegex(ValueError, 'runtime'):
                    self.m.bind_runtime(d, changed)

    def test_cli_refuses_to_recreate_runtime_for_committed_training(self):
        from scripts import prepare_fixed_memory as cli
        self.assertTrue(hasattr(cli, 'require_runtime_receipt'), 'CLI lifecycle guard is missing')
        with tempfile.TemporaryDirectory() as d:
            (Path(d)/'TRAINING_PROTOCOL.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'runtime'):
                cli.require_runtime_receipt(d)
            self.assertFalse((Path(d)/'RUNTIME.json').exists())

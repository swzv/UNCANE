import unittest
from unittest.mock import patch
from subprocess import CompletedProcess
from uncane.backend import cuda_device_name
from uncane.runtime import UnsupportedOperation


class DeviceDiscoveryTest(unittest.TestCase):
    def test_uses_reported_name(self):
        with patch("uncane.backend.subprocess.run", return_value=CompletedProcess([],0,"Available devices:\n  CUDA1: Tesla T4 (15360 MiB)\n","")):
            self.assertEqual(cuda_device_name("server", {}), "CUDA1")

    def test_missing_backend_fails_before_loading_weights(self):
        with patch("uncane.backend.subprocess.run", return_value=CompletedProcess([],0,"Available devices:\n","")):
            with self.assertRaises(UnsupportedOperation):
                cuda_device_name("server", {})

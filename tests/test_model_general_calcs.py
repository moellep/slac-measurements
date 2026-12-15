"""refresh_blem_model on the slac-db BLEM device"""

import threading
import unittest
from unittest.mock import patch

from pykern.pkcollections import PKDict


class _FakeBLEM:
    """BLEM device whose model_ctrl goes 1 then 0 after a put"""

    def __init__(self, name):
        self.name = name
        self.callback = None
        self.destroyed = False
        self.puts = []

    def accessor(self, name):
        if name != "model_ctrl":
            raise KeyError(name)
        return self

    def destroy(self):
        self.destroyed = True

    def monitor(self, callback):
        self.callback = callback
        # The monitor reports the current value first
        callback(PKDict(connected=True))
        callback(PKDict(value=0))

    def put(self, name, value):
        self.puts.append((name, value))
        # IOC runs the update on another thread
        threading.Thread(target=self._process).start()

    def _process(self):
        self.callback(PKDict(value=1))
        self.callback(PKDict(value=0))


class RefreshBLEMModelTests(unittest.TestCase):
    def test_waits_for_reset(self):
        import slac_measurements.model_general_calcs

        d = []

        def _device(name):
            d.append(_FakeBLEM(name))
            return d[-1]

        with patch("slac_devices.element.Device", side_effect=_device):
            slac_measurements.model_general_calcs.refresh_blem_model()
        self.assertEqual(d[0].name, "BLEM")
        self.assertEqual(d[0].puts, [("model_ctrl", 1)])
        self.assertTrue(d[0].destroyed)

    def test_initial_zero_does_not_end_wait(self):
        import slac_measurements.model_general_calcs

        class _NoProcess(_FakeBLEM):
            def _process(self):
                pass

        d = []

        def _device(name):
            d.append(_NoProcess(name))
            return d[-1]

        t = threading.Thread(
            target=slac_measurements.model_general_calcs.refresh_blem_model,
            daemon=True,
        )
        with patch("slac_devices.element.Device", side_effect=_device):
            t.start()
            t.join(0.5)
        self.assertTrue(t.is_alive())

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

from pykern.pkcollections import PKDict
from slac_devices.element.bpm import BPM
from slac_devices.element import DeviceError

from slac_measurements.wires.collection.base import BaseWireMeasurementCollection


def _collection(devices=None, **meta):
    """Minimal stand-in for a collection; avoids the log-dir setup validator."""
    wire = MagicMock()
    wire.device_name = "WS1"
    wire.meta = PKDict(area="L3", cs_name="WIRE:L3:1", **meta)
    return SimpleNamespace(
        beam_profile_device=wire,
        buffer=MagicMock(),
        beampath="CU_HXR",
        devices=devices,
        logger=MagicMock(),
        _detector_strings=["PMT1:L3", "BAD1:L3"],
    )


class CreateDeviceDictionaryTest(TestCase):
    @patch("slac_devices.element.reader.create_device")
    def test_create(self, create_device):
        def _create(name):
            if name.startswith("BAD"):
                raise DeviceError(f"unknown device={name}")
            return name + "-device"

        create_device.side_effect = _create
        c = _collection(jitter_bpms=["BPM1", "BPM2"], charge_toroids=["BPM2", "IM1"])
        d = BaseWireMeasurementCollection._create_device_dictionary(c)
        self.assertEqual(list(d), ["WS1", "PMT1", "BPM1", "BPM2", "IM1"])
        self.assertIs(d["WS1"], c.beam_profile_device)
        # duplicates are created once, bad names skipped with a warning
        self.assertEqual(create_device.call_count, 5)
        c.logger.warning.assert_called_once()


class GetDataFromBufferTest(TestCase):
    def test_scan_buffer(self):
        bpm = MagicMock(spec=BPM)
        bpm.scan_buffer.return_value = {"x": 1, "y": 2}
        bpm.buffer_data.return_value = 3
        jitter = MagicMock(spec=BPM)
        jitter.scan_buffer.return_value = {"x": 4, "y": 5}
        pmt = MagicMock()
        pmt.scan_buffer.return_value = 6
        c = _collection(charge_toroids=["BPM1"])
        c.beam_profile_device.scan_buffer.return_value = 7
        c.beam_profile_device.scan_address.return_value = "WIRE:L3:1:POSN"
        c.devices = {
            "WS1": c.beam_profile_device,
            "PMT1": pmt,
            "BPM1": bpm,
            "BPM2": jitter,
        }
        d = BaseWireMeasurementCollection._get_data_from_buffer(c)
        self.assertEqual(
            d,
            {
                "WS1": 7,
                "PMT1": 6,
                "BPM1": {"x": 1, "y": 2, "tmit": 3},
                "BPM2": {"x": 4, "y": 5},
            },
        )
        c.buffer.calibrate_trim.assert_called_once_with("WIRE:L3:1:POSN")
        bpm.buffer_data.assert_called_once_with(
            c.buffer, "tmit", retries=3, retry_delay=3.0, pad=True
        )
        jitter.buffer_data.assert_not_called()

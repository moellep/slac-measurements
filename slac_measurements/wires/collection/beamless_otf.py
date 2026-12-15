"""Buffer-less OTF collection — validates motor travel by polling RBV."""

import logging
from datetime import datetime

import numpy as np

from slac_devices.element.wire import Wire
import slac_measurements.device_compat
from slac_measurements.wires.collection.results import (
    MeasurementMetadata,
    WireMeasurementCollectionResult,
)
from slac_measurements.wires.motion.otf import initialize_otf_with_retry
from slac_measurements.wires.motion.utils import POLL_INTERVAL_S, poll_motor_rbv

logger = logging.getLogger(__name__)


def run_beamless_otf_scan(
    device: Wire,
    poll_interval_s: float = POLL_INTERVAL_S,
) -> WireMeasurementCollectionResult:
    """
    Execute OTF-style wire motion without buffer and record motor RBV.

    Parameters
    ----------
    device : Wire
        Initialized wire device (from slac_devices.element.reader.create_device).
    poll_interval_s : float
        Seconds between RBV reads (default 0.05 = 20 Hz).

    Returns
    -------
    WireMeasurementCollectionResult
        Position array in raw_data[device.device_name], metadata with scan ranges.
    """
    device = slac_measurements.device_compat.element_device(device)
    initialize_otf_with_retry(device, logger)
    positions = poll_motor_rbv(device, poll_interval_s)

    metadata = MeasurementMetadata(
        wire_name=device.device_name,
        area=device.meta.area,
        beampath=None,
        detectors=None,
        default_detector=None,
        scan_ranges={
            "x": tuple(device.get_range("x")),
            "y": tuple(device.get_range("y")),
            "u": tuple(device.get_range("u")),
        },
        timestamp=datetime.now(),
        active_profiles=device.get_active_profiles(),
        install_angle=device.get("install_angle"),
        notes="beamless otf motion test",
    )

    return WireMeasurementCollectionResult(
        raw_data={device.device_name: np.array(positions)},
        metadata=metadata,
    )

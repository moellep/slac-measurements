"""Accept old slac_devices devices where slac-measurements takes slac_devices.element ones

slac-measurements uses the devices in `slac_devices.element`. Callers may still
pass the older `slac_devices` devices (e.g. `slac_devices.magnet.Magnet`); they
are replaced by the element device of the same name.

:copyright: Copyright (c) 2026 The Board of Trustees of the Leland Stanford Junior University, through SLAC National Accelerator Laboratory (subject to receipt of any required approvals from the U.S. Dept. of Energy).  All Rights Reserved.
"""

from pykern.pkdebug import pkdc, pkdlog, pkdp
import pydantic
import slac_devices.element
import slac_devices.element.reader


def element_device(value):
    """Return value as a `slac_devices.element` device

    Args:
        value (object): an element device, an old `slac_devices.device.Device`,
            or anything else (returned unchanged, for the caller to validate)
    Returns:
        object: the element device named like an old device, else value
    Raises:
        slac_devices.element.DeviceError: an old device's name has no element
            device
    """
    if isinstance(value, slac_devices.element.Device) or not _is_old_device(value):
        return value
    return slac_devices.element.reader.create_device(value.name)


#: pydantic field validator, e.g. ``magnet: Annotated[Magnet, ElementDevice]``
ElementDevice = pydantic.BeforeValidator(element_device)


def _is_old_device(value):
    # Imported only here: the old classes load pyepics and slac-tools' LazyPV
    import slac_devices.device

    return isinstance(value, slac_devices.device.Device)

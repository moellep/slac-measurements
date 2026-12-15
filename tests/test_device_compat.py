"""Test slac_measurements.device_compat with real slac-db devices (no IOC needed)

:copyright: Copyright (c) 2026 The Board of Trustees of the Leland Stanford Junior University, through SLAC National Accelerator Laboratory (subject to receipt of any required approvals from the U.S. Dept. of Energy).  All Rights Reserved.
"""


def test_element_device():
    from pykern.pkunit import pkeq, pkok
    from slac_devices.element import magnet, screen, wire
    from slac_measurements import device_compat
    import slac_devices.element.reader
    import slac_devices.reader

    for n, c in (
        ("SOL1B", magnet.Magnet),
        ("OTR2", screen.Screen),
        ("WS28144", wire.Wire),
    ):
        o = slac_devices.reader.create_device(n)
        e = device_compat.element_device(o)
        pkok(isinstance(e, c), "old {} converted to type={}", n, type(e))
        pkeq(n, e.device_name)
        pkok(
            device_compat.element_device(e) is e,
            "element device {} not returned unchanged",
            n,
        )
    x = object()
    pkok(device_compat.element_device(x) is x, "other value not returned unchanged")


def test_element_device_field():
    from pykern.pkunit import pkeq, pkok
    from slac_devices.element.magnet import Magnet
    from slac_measurements import device_compat
    import pydantic
    import slac_devices.reader
    import typing

    class _Model(pydantic.BaseModel):
        model_config = pydantic.ConfigDict(arbitrary_types_allowed=True)
        magnet: typing.Annotated[Magnet, device_compat.ElementDevice]

    m = _Model(magnet=slac_devices.reader.create_device("SOL1B"))
    pkok(isinstance(m.magnet, Magnet), "field type={}", type(m.magnet))
    pkeq("SOL1B", m.magnet.device_name)

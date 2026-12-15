import time
from typing import Dict, Union

import numpy as np

from slac_devices.element.magnet import Magnet

from slac_devices.element.screen import Screen
from slac_devices.element.wire import Wire
from slac_measurements.beam_profile import BeamProfileMeasurement
import slac_measurements.device_compat

_MEME_BEAM_PATHS = (
    "CU_HXR",
    "CU_SXR",
    "CU_SPEC",
    "SC_DIAG0",
    "SC_BSYD",
    "SC_HXR",
    "SC_SXR",
    "FACET2E",
)


def quad_scan_optics(
    magnet: Magnet, beam_profile_device: Union[Screen, Wire], physics_model="BMAD"
) -> Dict:
    """Get rmat (6 x 6) from magnet to measurement device and twiss at measurement device"""
    magnet = slac_measurements.device_compat.element_device(magnet)
    beam_profile_device = slac_measurements.device_compat.element_device(beam_profile_device)
    # TODO: get optics from arbitrary devices (potentially in different beam lines)
    # have live BLEM model update
    if physics_model == "BLEM":
        refresh_blem_model()
    else:
        time.sleep(2)
    model_live = _get_model_from_device(beam_profile_device, physics_model, use_design=False)
    rmat = model_live.get_rmat(
        from_device=magnet.device_name,
        to_device=beam_profile_device.device_name,
    )
    model_design = _get_model_from_device(beam_profile_device, physics_model, use_design=True)
    twiss = model_design.get_twiss(beam_profile_device.device_name, pos='beg')
    return {"rmat": rmat, "design_twiss": twiss}


def get_optics_after_magnet(
    magnet: Magnet, beam_profile_device: Union[Screen, Wire], physics_model="BMAD"
) -> Dict:
    """Get rmat from end of magnet to measurement device"""
    magnet = slac_measurements.device_compat.element_device(magnet)
    beam_profile_device = slac_measurements.device_compat.element_device(beam_profile_device)
    # have live BLEM model update
    if physics_model == "BLEM":
        refresh_blem_model()
    else:
        time.sleep(2)
    model_live = _get_model_from_device(beam_profile_device, physics_model, use_design=False)
    full_rmat = model_live.get_rmat(
        from_device=magnet.device_name,
        to_device=beam_profile_device.device_name,
    )
    quad_rmat = model_live.get_rmat(
        from_device=magnet.device_name,
        to_device=magnet.device_name,
    )
    after_quad_rmat = full_rmat @ np.linalg.inv(quad_rmat)
    model_design = _get_model_from_device(beam_profile_device, physics_model, use_design=True)
    twiss = model_design.get_twiss(beam_profile_device.device_name, pos='beg')
    return {"after_quad_rmat": after_quad_rmat, "design_twiss": twiss}


def multi_device_optics(
    beam_profile_devices: list[Union[Screen, Wire]], physics_model="BMAD"
) -> Dict:
    """Get rmat and twiss from reference device to all measurement devices"""
    beam_profile_devices = [slac_measurements.device_compat.element_device(d) for d in beam_profile_devices]
    if physics_model == "BLEM":
        refresh_blem_model()
    else:
        time.sleep(2)
    model_live = _get_model_from_device(beam_profile_devices[-1], physics_model, use_design=False)
    beam_profile_device_names = [
        beam_profile_device.device_name for beam_profile_device in beam_profile_devices
    ]
    rmat = []
    ref_index = int(len(beam_profile_device_names) / 2)
    device_ref = beam_profile_device_names[ref_index]
    for device in beam_profile_device_names:
        rmat.append(model_live.get_rmat(device_ref, device))
    rmat = np.array(rmat)
    model_design = _get_model_from_device(beam_profile_devices[-1], physics_model, use_design=True)
    twiss = model_design.get_twiss(device_ref)
    return {"rmat": rmat, "design_twiss": twiss}


def refresh_blem_model():
    """Update the live BLEM model and wait until it's done

    Writing 1 to the BLEM device's ``model_ctrl`` (slac-db supplemental
    device) starts the update; the IOC sets it back to 0 when the model is
    ready. Waits for that 1 then 0, so the value the monitor reports first
    (usually 0) doesn't end the wait.
    """
    import threading
    import slac_devices.element

    d = slac_devices.element.Device("BLEM")
    started = threading.Event()
    done = threading.Event()

    def _on_update(update):
        v = update.get("value")
        if v is None:
            return
        if v != 0:
            started.set()
        elif started.is_set():
            done.set()

    try:
        d.accessor("model_ctrl").monitor(_on_update)
        d.put("model_ctrl", 1)
        done.wait()
    finally:
        d.destroy()


def _get_model_from_device(device, physics_model, use_design=False):
    from meme.model import Model
    import slac_db.device

    # first meme beam path (alphabetically) whose areas include the device's
    beam_path = next(
        (
            bp
            for bp in sorted(_MEME_BEAM_PATHS)
            if device.meta.area in slac_db.device.get_areas(bp)
        ),
        None,
    )
    if beam_path is None:
        raise ValueError(f"no meme beam path for area={device.meta.area} {device}")

    return Model(beam_path, model_source=physics_model, use_design=use_design)

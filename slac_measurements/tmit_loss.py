import warnings
from typing import Annotated, Optional

import numpy as np
from pydantic import model_validator
from slac_devices.element.beampath import Beampath
from slac_devices.element.reader import create_beampath
from slac_devices.element.wire import Wire
import slac_measurements.device_compat
from slac_measurements.measurement import Measurement
from slac_timing import Buffer


class TMITLoss(Measurement):
    """Measures percentage beam intensity loss across a wire scanner."""

    name: str = "TMIT Loss"
    buffer: Buffer
    beampath: str
    beam_profile_device: Annotated[Wire, slac_measurements.device_compat.ElementDevice]

    _beampath_obj: Optional[Beampath] = None
    bpms: Optional[dict] = None
    idx_upstream: Optional[list] = None
    idx_downstream: Optional[list] = None

    @model_validator(mode="after")
    def _setup_bpms(self) -> "TMITLoss":
        """Load BPMs from beampath and resolve upstream/downstream indices."""
        self._beampath_obj = create_beampath(self.beampath, device_types={"bpms"})
        all_bpms = self._beampath_obj.get_devices("bpms")
        if not all_bpms:
            raise LookupError("No BPMs found in beampath.")
        self.bpms = dict(
            sorted(all_bpms.items(), key=lambda item: item[1].meta.sum_l_meters)
        )

        bpms_upstream = self.beam_profile_device.meta.tmitloss["upstream"]
        bpms_downstream = self.beam_profile_device.meta.tmitloss["downstream"]
        bpm_names = list(self.bpms.keys())
        self.idx_upstream = [
            bpm_names.index(name) for name in bpms_upstream if name in self.bpms
        ]
        self.idx_downstream = [
            bpm_names.index(name) for name in bpms_downstream if name in self.bpms
        ]
        return self

    def measure(self, trim_offset: int = 0):
        """Acquire TMIT data and return percentage loss as a numpy array."""
        if trim_offset > 0:
            warnings.warn(
                "trim_offset is a temporary workaround for firmware that "
                "over-reports buffer length and will be removed once the "
                "firmware is fixed.",
                FutureWarning,
                stacklevel=2,
            )
        data = self._get_bpm_data(trim_offset=trim_offset)
        return self._calc_tmit_loss(data, self.idx_upstream, self.idx_downstream)

    def _get_bpm_data(self, trim_offset: int = 0) -> np.ndarray:
        """Collect TMIT buffer data from all BPMs. Returns shape (n_bpms, n_samples)."""
        buf_kwargs = {"pad": True}
        if trim_offset > 0:
            buf_kwargs["trim_offset"] = trim_offset
        return np.array([self._get_bpm_tmit(b, buf_kwargs) for b in self.bpms.values()])

    def _get_bpm_tmit(self, bpm, buf_kwargs: dict) -> np.ndarray:
        """TMIT buffer data for one BPM, NaN when the buffer can't supply it."""
        try:
            return np.asarray(
                bpm.buffer_data(self.buffer, "tmit", **buf_kwargs), dtype=float
            )
        except (TypeError, BufferError):
            return np.full(self.buffer.n_measurements, np.nan)

    @staticmethod
    def _calc_tmit_loss(
        data: np.ndarray, idx_upstream: list, idx_downstream: list
    ) -> np.ndarray:
        """Normalize TMIT data and compute percentage loss between upstream/downstream BPMs."""
        row_medians = np.nanmedian(data, axis=1, keepdims=True)
        ironed = data / row_medians

        mean_iron_upstream = np.nanmean(ironed[idx_upstream], axis=0)
        normed = ironed / mean_iron_upstream

        mean_upstream = np.nanmean(normed[idx_upstream], axis=0)
        mean_downstream = np.nanmean(normed[idx_downstream], axis=0)

        return (mean_upstream - mean_downstream) * 100

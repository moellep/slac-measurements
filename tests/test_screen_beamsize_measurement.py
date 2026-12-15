import unittest
from unittest.mock import MagicMock
from slac_devices.element.screen import Screen
from slac_measurements.screen_profile import (
    ScreenBeamProfileMeasurement,
    ScreenBeamProfileMeasurementResult,
)
from slac_measurements.image.processing import ImageProcessor
import numpy as np


class TestScreenBeamProfileMeasurement(unittest.TestCase):
    def setUp(self):
        # create a mock Screen device
        self.screen = MagicMock(Screen)
        self.screen.get.side_effect = {"resolution": 1.0}.__getitem__
        self.screen.meta_dump.return_value = {"device_name": "OTR11"}

        def mock_get_image(*args):
            image = np.zeros((100, 100))
            image[40:60, 40:60] = 255
            return image

        self.screen.get_image.side_effect = mock_get_image

    def test_measure(self):
        measurement = ScreenBeamProfileMeasurement(beam_profile_device=self.screen)
        result = measurement.measure()
        self.assertIsInstance(result, ScreenBeamProfileMeasurementResult)

        assert result.processed_images.shape == (1, 100, 100)
        assert result.total_intensities.shape == ()
        assert np.allclose(result.rms_sizes, np.array([7.6924137, 7.6924137]))
        assert np.allclose(result.rms_sizes_all, np.array([[7.6924137, 7.6924137]]))
        assert np.allclose(result.centroids.flatten(), np.array([49.5, 49.5]))
        assert np.allclose(
            result.total_intensities, np.array([result.processed_images.sum()])
        )

        assert result.metadata == measurement.model_dump()
        assert result.metadata["beam_profile_device"] == {"device_name": "OTR11"}

    def test_off_center_centroid_is_xy(self):
        x, y = np.indices((100, 200))
        image = 255 * np.exp(-0.5 * (((x - 30) / 3) ** 2 + ((y - 140) / 6) ** 2))
        self.screen.get_image.side_effect = None
        self.screen.get_image.return_value = image

        for processor in [
            ImageProcessor(),
            ImageProcessor(center=True),
            ImageProcessor(crop=True),
            ImageProcessor(center=True, crop=True),
        ]:
            measurement = ScreenBeamProfileMeasurement(
                beam_profile_device=self.screen, image_processor=processor
            )
            result = measurement.measure()
            assert np.allclose(result.centroids.flatten(), [30, 140], atol=0.5)
            assert np.allclose(result.rms_sizes, [3, 6], atol=0.5)

    def test_measure_without_fitting(self):
        measurement = ScreenBeamProfileMeasurement(
            beam_profile_device=self.screen, fit_profile=False
        )
        result = measurement.measure()
        self.assertIsInstance(result, ScreenBeamProfileMeasurementResult)

        assert result.processed_images.shape == (1, 100, 100)

        assert result.metadata == measurement.model_dump()

    def test_multiple_shot_measure(self):
        measurement = ScreenBeamProfileMeasurement(
            beam_profile_device=self.screen, n_shots=10
        )
        result = measurement.measure()
        self.assertIsInstance(result, ScreenBeamProfileMeasurementResult)

        assert result.processed_images.shape == (10, 100, 100)
        assert result.rms_sizes.shape == (2,)
        assert result.total_intensities.shape == ()

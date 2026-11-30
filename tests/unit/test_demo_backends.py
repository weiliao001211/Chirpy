"""Regression checks for the independently installable demo backend."""
from types import SimpleNamespace
import unittest

import numpy as np

from chirpy.data import ImageData
from chirpy.geometry import ImageGrid2D
from chirpy.experimental.fd_backend import HelmholtzOperator, NonlinearLS
from chirpy.optimization.algorithm.cg_time import CG_Time
from chirpy.optimization.operator._kwave_python import Simulation


class DemoBackendTests(unittest.TestCase):
    def test_reference_speed_does_not_follow_the_model_maximum(self):
        c = np.full((17, 17), 1500., np.float32)
        c[8, 8] = 1580.
        mask = np.zeros(c.shape, dtype=bool)
        mask[6, 6] = True
        sim = Simulation(
            SimpleNamespace(N=c.shape, spacing=(.5e-3, .5e-3), Nt=2, dt=1e-8),
            SimpleNamespace(sound_speed=c, sound_speed_ref=1500., density=1000.),
            SimpleNamespace(p_mask=mask, p=np.ones((1, 2), np.float32), p_mode='additive'),
            SimpleNamespace(mask=mask, record=['p_final']),
            pml_size=(3, 3), pml_alpha=(2., 2.), device='cpu', dtype=np.float32,
            quiet=True,
        ).setup()
        self.assertEqual(sim.c_ref, 1500.)
        self.assertEqual(float(np.max(sim.c0)), 1580.)

    def test_coarse_initialization_preserves_constant_water(self):
        fine = ImageGrid2D(nx=240, ny=240, dx=1e-3, dy=1e-3)
        coarse = ImageGrid2D(nx=160, ny=160, dx=1.5e-3, dy=1.5e-3)
        image = ImageData(np.full((240, 240), 1500., np.float32), grid=fine)
        result = image.downsample_to(coarse, allow_stretch=True)
        np.testing.assert_allclose(result.array, 1500.)

    def test_scalar_fd_history_keeps_the_other_parameter(self):
        c = np.arange(16, dtype=float).reshape(4, 4) + 1450.
        a = np.arange(16, dtype=np.float32).reshape(4, 4) / np.float32(10.)
        operator = HelmholtzOperator(SimpleNamespace(), np.ones(1), np.zeros((1, 1, 1)))
        operator.set_step([0], c, a)
        objective = SimpleNamespace(_op=operator, _ge=SimpleNamespace(_op=operator))
        grid = ImageGrid2D(nx=4, ny=4, dx=1e-3, dy=1e-3)
        optimizer = CG_Time()
        c_record, a_record = optimizer._snapshot_models(objective, ImageData(a, grid=grid), kind='alpha')
        np.testing.assert_array_equal(c_record, c)
        np.testing.assert_array_equal(a_record, a)
        c_record, a_record = optimizer._snapshot_models(objective, ImageData(c, grid=grid), kind='c')
        np.testing.assert_array_equal(c_record, c)
        np.testing.assert_array_equal(a_record, a)


if __name__ == '__main__':
    unittest.main()

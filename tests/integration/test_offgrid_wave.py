"""Bilinear sub-grid propagation agrees with a grid-node superposition."""

import numpy as np
import pytest

from chirpy.geometry import ImageGrid2D, TransducerArray2D, GeometryConfigurator
from chirpy.optimization.operator import WaveOperator
from chirpy.signals import GaussianModulatedPulse

pytestmark = [pytest.mark.slow, pytest.mark.kwave]


def test_offgrid_source_and_receiver_match_node_superposition():
    grid = ImageGrid2D(nx=24, ny=28, dx=1e-3, dy=1e-3)
    corners = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    tx_nodes = corners + [5, 7]
    rx_nodes = corners + [17, 19]

    def positions(nodes):
        return np.vstack((grid.xi[nodes[:, 0]], grid.yi[nodes[:, 1]]))

    def weights(x, y):
        return np.array([(1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y])

    tx_weights, rx_weights = weights(0.3, 0.4), weights(0.2, 0.6)
    offgrid_array = TransducerArray2D(
        positions=np.column_stack(
            (positions(tx_nodes) @ tx_weights, positions(rx_nodes) @ rx_weights)
        ),
        is_tx=np.array([True, False]),
        is_rx=np.array([False, True]),
    )
    node_array = TransducerArray2D(
        positions=np.column_stack((positions(tx_nodes), positions(rx_nodes))),
        is_tx=np.array([True] * 4 + [False] * 4),
        is_rx=np.array([False] * 4 + [True] * 4),
    )
    c = np.full(grid.shape, 1500.0, np.float32)

    def predict(array, offgrid):
        geom = GeometryConfigurator(grid, array, use_offgrid=offgrid)
        geom.configure_acceptance(delta=-1)
        op = WaveOperator(
            dict(sound_speed=c),
            20e-6,
            geom_config=geom,
            pulse=GaussianModulatedPulse(f0=3e5),
            c_ref=1500.0,
            cfl=0.2,
            pml_size=4,
            pml_alpha=2.0,
            kwave_backend="python",
            record_full_wf=False,
        )
        return op.forward(c)

    actual = predict(offgrid_array, True)[0, 0]
    reference = np.einsum(
        "i,ijt,j->t", tx_weights, predict(node_array, False), rx_weights
    )
    assert np.linalg.norm(reference) > 0
    np.testing.assert_allclose(actual, reference, rtol=2e-5, atol=1e-7)

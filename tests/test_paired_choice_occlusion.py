import unittest

import jax
import jax.numpy as jnp
import numpy as np

from experiments import paired_choice_occlusion as assay
from src import paired_occlusion_histories as world
from src import predictive_rgb_nca as nca


class PairedChoiceTest(unittest.TestCase):
    def test_intact_forecast_matches_normal_entry_point(self):
        params = nca.init(jax.random.PRNGKey(11), channels=3)
        params["rgb_readout"] = jnp.ones((3, 3))
        records = world.pair()
        rgb = assay.observations(records, False)
        np.testing.assert_array_equal(rgb[0, -1], rgb[1, -1])
        visible = assay.observations(records, True)
        self.assertFalse(np.array_equal(visible[:, -2:], rgb[:, -2:]))
        np.testing.assert_array_equal(rgb[0], records[0]["frames"][:8])
        _, predicted = assay.readouts(params, rgb, 2, 6, False)
        np.testing.assert_allclose(predicted, nca.rollout(params, rgb, 6, 2),
                                   atol=1e-7, rtol=1e-6)

    def test_only_hidden_neighbor_weights_are_gated(self):
        params = nca.init(jax.random.PRNGKey(4), channels=3)
        before = np.asarray(params["perception"])
        blocked = np.asarray(assay.block_neighbors(params)["perception"])
        np.testing.assert_array_equal(before[:, :, 3:], blocked[:, :, 3:])
        np.testing.assert_array_equal(before[1, 1], blocked[1, 1])
        neighbors = np.ones((3, 3), dtype=bool)
        neighbors[1, 1] = False
        self.assertFalse(np.any(blocked[neighbors][:, :3]))

    def test_no_information_and_selective_decisions(self):
        labels = np.array([-1, 1])
        tied = assay.choices([0., 0.], labels, 0.)
        self.assertEqual(tied["forced_accuracy"], 0.5)
        self.assertIsNone(tied["accepted_accuracy"])
        partial = assay.choices([0.1, 2.], labels, 0.5)
        self.assertEqual(partial["optional_side"], [0, 1])
        self.assertEqual(partial["accepted_accuracy"], 1.)

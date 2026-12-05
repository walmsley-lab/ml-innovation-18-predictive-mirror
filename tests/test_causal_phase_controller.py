import unittest
import jax.numpy as jnp
import numpy as np
from experiments.causal_phase_controller import data,predict

class CausalPhaseTests(unittest.TestCase):
    def test_causal(self):
        x,_=data(11,4)
        p=jnp.ones(11)*.1
        changed=x.at[:,12:,0].add(10)
        for mode in ("phase","nonphase"):
            np.testing.assert_allclose(predict(p,x,mode)[:,:12],predict(p,changed,mode)[:,:12])

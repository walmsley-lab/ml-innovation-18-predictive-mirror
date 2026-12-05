import unittest
import numpy as np
from experiments.rgb_phase_validation import data
class ValidationTests(unittest.TestCase):
    def test_data(self):
        x,v,y=data(11,4)
        self.assertEqual(x.shape,y.shape)
        self.assertTrue(np.all(np.asarray(x)[np.asarray(v)==0]==0))

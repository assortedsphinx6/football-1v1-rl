"""Hand-authored geometric examples only. No environment or learner imports."""
from pathlib import Path
import runpy
import unittest
import numpy as np

b=runpy.run_path(str(Path(__file__).with_name("bounds.py")))
arr=np.array


class Bounds(unittest.TestCase):
    def test_fractional_semimplicit_motion(self):
        for t,s in [(.025,.01),(.05,.02),(.075,.04),(.10,.06),(.55,1.32),(.60,1.545)]:
            self.assertAlmostEqual(b["reset_travel"](t),s)

    def test_swept_interval(self):
        for r,dr,d,q in [([1.,1.],[-2.,0.],1.,.5),([1.,0.],[1.,0.],1.,0.),
                         ([2.,0.],[-.5,0.],1.5,1.),([0.,.7],[0.,0.],.7,0.)]:
            gap,at=b["swept"](arr(r),arr(dr))
            self.assertAlmostEqual(gap,d);self.assertAlmostEqual(at,q)

    def test_mandatory_release_cutoff(self):
        short=b["possession"]([[22.,0.],[22.1,0.]])
        self.assertEqual(b["status"](*short[:2]),"impossible")
        # Contact during a subsequent flight segment is a save. Possession ends
        # at the incoming mandatory release node, even when the shot can be saved.
        lo,up,*_=b["flight"](arr([23.5,0]),arr([0.,0]),arr([22.1,0]),arr([20.,0]))
        self.assertEqual(b["status"](lo,up),"feasible")
        inside=b["possession"]([[22.81,0.],[22.81,0.]])
        self.assertEqual(b["status"](*inside[:2]),"feasible")

    def test_wall_removes_one_component(self):
        v=b["outgoing_velocity"](arr([24.5,1.]),arr([.01,.05]),.05)
        np.testing.assert_allclose(v,[0.,1.])
        self.assertAlmostEqual(b["box_distance"](arr([25.4,0]),arr([25.4,1]),b["LOW"],b["HIGH"]),.9)
        lo,up,*_=b["flight"](arr([24.5,8]),arr([0.,-2]),arr([24.,0]),arr([20.,0]))
        self.assertEqual(b["status"](lo,up),"impossible")

    def test_goal_tie_is_not_a_strict_save_witness(self):
        # Circle tangent at the goal plane; no strictly earlier path point touches it.
        gap,q=b["swept"](arr([-1.,.7]),arr([1.,0.]))
        self.assertAlmostEqual(gap,.7);self.assertEqual(q,1.)
        self.assertEqual(b["status"](.7,.7),"unresolved")


if __name__=="__main__":
    unittest.main()

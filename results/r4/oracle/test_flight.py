"""Hand-authored analytical cases, with no simulator resets or policy calls."""
import numpy as np
from flight import certificates, EPS, R

def test_direct_ray_through_stationary_keeper():
    state=dict(keeper=[23.,0.],keeper_v=[0.,0.],ball=[22.,0.],ball_v=[10.,0.])
    lo,hi,w=certificates(state)
    assert lo<=hi<R-EPS and 0<w['time_s']<=.03+EPS

def test_far_post_is_out_of_reach():
    lo,hi,w=certificates(dict(keeper=[24.5,12.],keeper_v=[0.,4.],ball=[24.,0.],ball_v=[20.,0.]))
    assert R+EPS<lo<=hi+EPS and w is None

def test_mirrored_flight_with_wall_reaction():
    s=dict(keeper=[24.48,1.8],keeper_v=[3.1,-1.2],ball=[23.,0.],ball_v=[15.,2.])
    a=certificates(s)
    b=certificates({k:np.asarray(v)*[1,-1] for k,v in s.items()})
    np.testing.assert_allclose(a[:2],b[:2],atol=2e-7,rtol=0)

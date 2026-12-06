"""Hand-authored incoming states exercise the production event boundary without resets."""
import json
import numpy as np
import pytest
from football_rl.env import FootballEnv,Scenario,State
from football_rl.opponents import Steering
from dataclasses import asdict
from run import state,plain,planned,validate_step,PITCH

@pytest.mark.parametrize('shot,k,b,opponent',[
    (False,[23.5,0],[7.,2.],'dribbling'),(False,[24.5,0],[18.,0.],'direct'),
    (True,[24.5,0.],[24.2,0.],'direct'),(True,[13.,9.],[24.7,0.],'direct'),
    (False,[18.45,0.],[17.7,0.],'direct')])
def test_witness(shot,k,b,opponent):
    env=FootballEnv(config=PITCH,opponent=opponent)
    env.scenario=Scenario(7.,2.,5.,20.,9.,0.)
    env.scenario_id=1980000000;env.opponent_id=opponent
    env.steering=Steering(.5,.6,.1) if opponent=='dribbling' else None
    vel=np.array([20. if shot else 5.,0.]); pos=np.array(b)
    env.state=State(pos,vel,np.array(k),np.array([1.,0.]),pos,vel,shot=shot,target_y=0. if shot else None)
    pre=state(env.state);action=np.array([1.,0.],dtype='float32');latent=asdict(env.scenario)
    plan=planned(pre,action,latent,env.steering)
    _,reward,term,trunc,info=env.step(action)
    item=dict(pre=pre,post=state(env.state),action=action,plan=plan,reward=reward,fraction=info.get('event_fraction',1.),terminated=term,truncated=trunc)
    x=json.loads(json.dumps(item,default=plain))
    validate_step(x,latent,env.steering)
    x['fraction']=-1.
    with pytest.raises(AssertionError):validate_step(x,latent,env.steering)

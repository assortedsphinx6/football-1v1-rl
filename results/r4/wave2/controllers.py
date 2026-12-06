"""Three possession forecasts feeding one receding-horizon interception objective."""
from dataclasses import dataclass
import numpy as np
from football_rl.config import PitchConfig
from football_rl.opponents import Steering

C = PitchConfig()
H = C.dt
SCALE = np.array([C.length, C.half_width])


@dataclass(frozen=True)
class PathHint:
    """The entire privileged input. No aim, shot speed, scenario ID or keeper fields."""
    dribble_speed: float
    release_distance: float
    steering: Steering | None


def path_hint(env):
    return PathHint(env.scenario.dribble_speed, env.scenario.release_distance, env.steering)


class PossessionPlanner:
    def __init__(self, kind, hint=None):
        assert kind in ('current', 'history', 'oracle') and (hint is not None) == (kind == 'oracle')
        self.kind = kind
        self.hint = hint
        self.last_heading = None

    def __call__(self, obs):
        b, k = obs[8:10] * SCALE, obs[4:6] * SCALE
        v = obs[10:12].astype(float) * max(C.shot_speed)
        kv = obs[6:8].astype(float) * C.keeper_speed
        tick = round(float(obs[13]) * C.horizon / H)
        # Node zero is the incoming frame. Each later node is a dribble endpoint.
        limit = max(0, round(C.dribble_deadline / H) - tick)
        release = self.hint.release_distance if self.hint else np.mean(C.release_distance)
        if self.hint:
            points = [b]
            for j in range(limit):
                last = points[-1]
                if C.length - last[0] <= release:
                    break
                speed = self.hint.dribble_speed
                velocity = (self.hint.steering.velocity((tick+j)*H, last[1], speed, C.half_width, H)
                            if self.hint.steering else np.array([speed, 0.]))
                points.append(last + H * velocity)
            nodes = np.array(points)
        else:
            heading = float(np.arctan2(v[1], v[0]))
            future = np.arange(1, limit+1) * H
            headings = np.full_like(future, heading)
            if self.kind == 'history' and self.last_heading is not None:
                # Midpoint of the scripted public frequency range. Estimate the
                # quadrature term from two observed headings one frame apart.
                omega = 2*np.pi*.65
                quadrature = (heading*np.cos(omega*H) - self.last_heading) / np.sin(omega*H)
                headings = np.clip(heading*np.cos(omega*future) + quadrature*np.sin(omega*future), -.75, .75)
            if self.kind == 'history':
                self.last_heading = heading
            velocity = np.linalg.norm(v) * np.column_stack([np.cos(headings), np.sin(headings)])
            nodes = np.vstack([b, b + H*np.cumsum(velocity, axis=0)])
            reached = np.flatnonzero(C.length - nodes[:, 0] <= release)
            if len(reached):
                nodes = nodes[:reached[0]+1]
            nodes[:, 1] = np.clip(nodes[:, 1], -C.half_width, C.half_width)
        # Each node defines a constant legal desired velocity toward its clipped
        # location. Closed-form free actuator motion until saturation, endpoint
        # clipped to the keeper box. This ranking approximation ignores intervening
        # wall velocity resets. The actual submitted first command uses native physics.
        targets = np.clip(nodes, [C.keeper_x_bounds[0], -C.half_width],
                          [C.keeper_x_bounds[1], C.half_width])
        offset = targets - k
        commands = offset / np.maximum(np.linalg.norm(offset, axis=1, keepdims=True), 1e-12)
        dv = C.keeper_speed * commands - kv
        distance = np.linalg.norm(dv, axis=1)
        steps = np.arange(len(nodes))
        ramp = np.minimum(steps, np.floor(distance / (C.keeper_accel * H)))
        gain = (ramp*(ramp+1)*C.keeper_accel*H / (2*np.maximum(distance, 1e-12)) + steps-ramp)
        projected = np.clip(k + H*(steps[:,None]*kv + gain[:,None]*dv),
                            [C.keeper_x_bounds[0], -C.half_width], [C.keeper_x_bounds[1], C.half_width])
        gaps = np.linalg.norm(nodes - projected, axis=1)
        feasible = np.flatnonzero(gaps <= C.reach)
        index = int(feasible[0]) if len(feasible) else int(np.argmin(gaps))
        return commands[index].astype(np.float32)


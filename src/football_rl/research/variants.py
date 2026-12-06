"""Versioned environment contract. Policy-facing spaces, rewards and info stay frozen."""

from dataclasses import asdict, dataclass, fields, replace

import gymnasium as gym
import numpy as np

from ..config import PitchConfig
from ..env import FootballEnv, State, bounded_action, keeper_motion
from ..geometry import DISTANCE_SQ_ATOL, contact_fraction, field_crossing, first_event
from ..opponents import adaptive_target
from .reservations import PROTECTED
from .feint import FeintConfig, FeintSteering
from .pressure import pressure_ttc
from .shot import Release, SCALES_DEG, noisy_target, shot_fixed_exit, standardized_draw

# Source revisions for the supported rule sets. The original runners live at these pins.
VERSIONS = {
    "baseline-v1": "27527610ce9f31cf62d5ba95ccd2f526e74a1114",
    "shot-v1": "9104693520d1662bfd62630b3cb2f2f41f8e37a3",
    "pressure-v1": "a877c359da0172abb26932c198aa13f28b290ef4",
    "feint-v1": "eb14022476b439454496ce4ca8fbd5944f15c440",
    "blind-uniform-v1": "4c8f21500926b98dcab0f3796c65e5d0d8025ea0",
    "blind-matched-v1": "4c8f21500926b98dcab0f3796c65e5d0d8025ea0",
    "composition-fixture-v1": None,
}


@dataclass(frozen=True)
class Variant:
    name: str = "baseline-v1"
    opponent: str = "direct"
    sigma_degrees: int = 0
    arm: str = "A0"

    aim_probabilities: tuple[float, ...] | None = None

    def __post_init__(self):
        if self.name in ("blind-uniform-v1", "blind-matched-v1") and (
            self.opponent != "direct" or self.sigma_degrees != 0
        ):
            raise ValueError(
                "R3 blind aim requires direct approach and zero shot error"
            )
        if self.name == "blind-matched-v1":
            probs = self.aim_probabilities
            if (
                not isinstance(probs, (list, tuple))
                or len(probs) != 5
                or any(
                    type(p) not in (int, float) or not np.isfinite(p) or p < 0
                    for p in probs
                )
                or not np.isclose(sum(probs), 1)
            ):
                raise ValueError("Supply the five frozen R3 target probabilities")
            object.__setattr__(self, "aim_probabilities", tuple(probs))
        elif self.aim_probabilities is not None:
            raise ValueError("Only blind-matched-v1 takes a fitted target distribution")
        if self.name not in VERSIONS or self.opponent not in (
            "direct",
            "adaptive",
            "dribbling",
        ):
            raise ValueError("Unknown variant or opponent")
        if type(self.sigma_degrees) is not int or self.sigma_degrees not in SCALES_DEG:
            raise ValueError("Unknown shot scale")
        if self.arm not in ("A0", "A1", "A2", "A3", "A4"):
            raise ValueError("Unknown steering arm")
        if self.arm != "A0" and self.name not in ("feint-v1", "composition-fixture-v1"):
            raise ValueError("Steering requires the feint variant")
        if (
            self.name == "feint-v1"
            and self.opponent != "direct"
            or self.name == "composition-fixture-v1"
            and self.opponent == "dribbling"
        ):
            raise ValueError("Feint requires fixed direct approach")
        if self.sigma_degrees and self.name in ("baseline-v1", "feint-v1"):
            raise ValueError("This variant has no shot noise")
        if self.name == "pressure-v1" and self.opponent != "adaptive":
            raise ValueError("Pressure v1 requires adaptive aim")


def blind_target(cfg, sid, probabilities):
    """R3a common uniform draw and five-point target support, private until release."""
    limit = min(cfg.target_y_limit, np.nextafter(cfg.goal_half_width, 0.0))
    draw = np.random.Generator(np.random.PCG64([sid, 1970200000])).random()
    cdf = np.cumsum(probabilities)
    cdf[-1] = 1.0
    return float(
        np.linspace(-limit, limit, 5)[np.searchsorted(cdf, draw, side="right")]
    )


def make_env(variant=Variant(), *, scenario_ids=None, **kwargs):
    if variant.name == "baseline-v1" and scenario_ids is None:
        return FootballEnv(opponent=variant.opponent, **kwargs)
    return ResearchEnv(variant, scenario_ids, **kwargs)


class ResearchEnv(FootballEnv):
    """Adapt only the possession decision in the frozen discrete-time transition."""

    def __init__(self, variant, scenario_ids, **kwargs):
        if (
            not isinstance(scenario_ids, range)
            or scenario_ids.step != 1
            or not scenario_ids
        ):
            raise ValueError("Supply a registered nonempty half-open scenario range")
        if scenario_ids.start < 0 or any(
            max(scenario_ids.start, r.start) < min(scenario_ids.stop, r.stop)
            for r in PROTECTED
        ):
            raise ValueError("Range is negative, historical or quarantined")
        super().__init__(opponent=variant.opponent, **kwargs)
        frozen = PitchConfig()
        if any(
            not np.array_equal(getattr(self.config, f.name), getattr(frozen, f.name))
            for f in fields(frozen)
        ):
            raise ValueError("v1 mechanical compatibility requires the frozen pitch")
        self.variant = variant
        self.scenario_ids = scenario_ids
        self.sigma_degrees = variant.sigma_degrees
        self.release = None
        self.trigger_ttc = None
        self.feint = None

    def reset(self, *, seed=None, options=None):
        sid = (options or {}).get("scenario_id")
        if type(sid) is not int or sid not in self.scenario_ids:
            raise ValueError("An explicitly allocated integer scenario_id is required")
        observation, info = super().reset(seed=seed, options=options)
        self.release = self.trigger_ttc = self.incoming_ball_v = None
        self.feint = (
            None
            if self.variant.arm == "A0"
            else FeintSteering(
                self.variant.arm, sid, self.scenario, self.config, FEINT_CONFIG
            )
        )
        return observation, info

    def _possession(self, s, dt):
        """Read incoming state only. Existing contact and flight bypass this function."""
        c = self.config
        mandatory = (
            c.length - s.ball[0] <= self.scenario.release_distance
            or s.time >= c.dribble_deadline
        )
        if not mandatory and self.variant.name in (
            "pressure-v1",
            "composition-fixture-v1",
        ):
            self.trigger_ttc = pressure_ttc(s, c)
        if mandatory or self.trigger_ttc is not None:
            intended = self.scenario.target_y
            if self.opponent_id == "adaptive":
                intended = adaptive_target(s.ball, s.keeper, c, intended)
            elif self.variant.name in ("blind-uniform-v1", "blind-matched-v1"):
                intended = blind_target(
                    c, self.scenario_id, self.variant.aim_probabilities or (0.2,) * 5
                )
            realized, z = intended, None
            if self.sigma_degrees:
                z = standardized_draw(self.scenario_id)
                realized = noisy_target(
                    s.ball, c.length, intended, self.sigma_degrees, z
                )
            self.incoming_ball_v = tuple(s.ball_v)
            self.release = Release(
                s.steps,
                s.time,
                tuple(s.ball),
                tuple(s.keeper),
                tuple(s.keeper_v),
                intended,
                realized,
                z,
            )
            direction = np.array([c.length, realized]) - s.ball
            velocity = self.scenario.shot_speed * direction / np.linalg.norm(direction)
            return True, realized, np.zeros(2), velocity
        if self.feint is not None:
            velocity = self.feint.velocity(
                tuple(s.ball),
                tuple(s.ball_v),
                tuple(s.keeper),
                tuple(s.keeper_v),
                s.steps,
                s.time,
                dt,
            )
        elif self.steering is not None:
            velocity = self.steering.velocity(
                s.time, s.ball[1], self.scenario.dribble_speed, c.half_width, dt
            )
        else:
            return False, s.target_y, s.attacker_v, s.ball_v
        return False, s.target_y, velocity, velocity

    def step(self, action):
        s, c = self.state, self.config
        if s is None or s.outcome != "ongoing":
            raise gym.error.ResetNeeded("Call reset before stepping a new encounter")
        action = bounded_action(action)
        relative = s.ball - s.keeper
        if (
            self.contact_enabled
            and relative @ relative <= c.reach**2 + DISTANCE_SQ_ATOL
        ):
            u = 0.0
            self.state = replace(
                s, steps=s.steps + 1, outcome="save" if s.shot else "interception"
            )
        else:
            # Integer frame times avoid an extra step at the deadline or horizon.
            next_time = min((s.steps + 1) * c.dt, c.horizon)
            dt = next_time - s.time
            keeper_end, keeper_v = keeper_motion(s, action, c, dt)
            if s.shot:
                shot, target_y, attacker_v, ball_v = (
                    True,
                    s.target_y,
                    np.zeros(2),
                    s.ball_v,
                )
            else:
                shot, target_y, attacker_v, ball_v = self._possession(s, dt)
            ball_delta = dt * ball_v
            keeper_delta = keeper_end - s.keeper
            contact = (
                contact_fraction(relative, ball_delta - keeper_delta, c.reach)
                if self.contact_enabled
                else None
            )
            crossing = field_crossing(s.ball, ball_delta, c, target_y)
            u, outcome = first_event(contact, crossing, shot)
            ball = (
                crossing[2] if outcome in ("goal", "miss") else s.ball + u * ball_delta
            )
            if outcome == "ongoing" and next_time >= c.horizon:
                outcome = "truncated"
            time = next_time if u == 1 else s.time + u * dt
            # Interior terminal snapshots use the velocity of the projected linear path.
            attacker = s.attacker if shot else ball.copy()
            self.state = State(
                attacker,
                attacker_v,
                s.keeper + u * keeper_delta,
                keeper_v if u == 1 else keeper_delta / dt,
                ball,
                ball_v,
                shot,
                time,
                s.steps + 1,
                outcome,
                target_y,
            )
        info = self._info(u)
        outcome = self.state.outcome
        return (
            self._observation(),
            info["base_reward"],
            outcome not in ("ongoing", "truncated"),
            outcome == "truncated",
            info,
        )

    def terminal_record(self, info):
        """Call after step returns terminal info. This trace never enters policy input."""
        s = self.state
        if (
            s is None
            or s.outcome == "ongoing"
            or info != self._info(info["event_fraction"])
        ):
            raise ValueError("Expected this encounter's terminal info")
        release = self.release
        detail = {
            "interception": "pre_release_interception",
            "miss": "natural_miss",
        }.get(s.outcome, s.outcome)
        on_target, fixed, velocity = None, None, None
        if release is not None:
            on_target = bool(abs(release.realized_y) < self.config.goal_half_width)
            velocity = tuple(s.ball_v)
            outcome, time, point = shot_fixed_exit(release, s.ball_v, self.config)
            fixed = dict(outcome=outcome, time=time, point=point)
            if s.outcome == "save":
                detail = "on_target_save" if on_target else "off_target_contact"
        row = dict(
            **info,
            sigma_degrees=self.sigma_degrees,
            detail=detail,
            on_target=on_target,
            release=asdict(release) if release else None,
            velocity=velocity,
            shot_fixed=fixed,
        )

        if self.variant.name in ("pressure-v1", "composition-fixture-v1"):
            reason = None
            if release is not None:
                reason = "mandatory" if self.trigger_ttc is None else "pressure"
            row.update(
                timing="reactive",
                release_reason=reason,
                trigger_ttc=self.trigger_ttc,
                release_depth=(
                    self.config.length - release.origin[0] if release else None
                ),
                incoming_ball_v=self.incoming_ball_v,
            )
        return row


# Mohzak’s sealed v1 steering constants, verified against the owner results tree.
FEINT_CONFIG = FeintConfig(
    heading_rad=0.35,
    max_turn_rad_s=1.5,
    max_attacker_accel_m_s2=8,
    wall_limit_m=11.9,
    max_distance_m=11,
    min_closing_m_s=1,
    bait_min_time_s=0.65,
    cut_min_time_s=0.3,
    max_contact_time_s=2,
    min_inward_keeper_m_s=1,
    min_bait_heading_rad=0.315,
    min_lateral_keeper_m_s=1.5,
    min_lateral_increment_m_s=0.8,
    timed_age_steps=8,
    expiry_age_steps=12,
    bait_seed_tag=1380341297,
)

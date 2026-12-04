"""Count successful scenario constructions and reject a reserved ID before sampling."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from football_rl.env import FootballEnv, Scenario
from football_rl.opponents import BANKS

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pytest", "checkers", "smoke"])
    parser.add_argument("log", type=Path)
    parser.add_argument("args", nargs="*")
    args = parser.parse_args()
    counts, attempts = Counter(), Counter()
    original_scenario, original_env = Scenario.from_id, FootballEnv.__init__

    def guarded(cls, scenario_id, config):
        bank = next((name for name, ids in BANKS.items() if scenario_id in ids), "outside_m2_banks")
        if bank in ("final_id", "held_out"):
            attempts[bank] += 1
            raise AssertionError("Reserved scenario requested")
        obj = original_scenario(scenario_id, config)
        counts[bank] += 1
        return obj

    def guard_env(self, *args, **kwargs):
        if kwargs.get("bank") in ("final_id", "held_out"):
            attempts[kwargs["bank"]] += 1
            raise AssertionError("Reserved env requested")
        original_env(self, *args, **kwargs)

    Scenario.from_id, FootballEnv.__init__ = classmethod(guarded), guard_env
    try:
        if args.mode == "pytest":
            import pytest
            sys.exit(pytest.main(["-q", "-ra"]))
        elif args.mode == "checkers":
            import gymnasium as gym
            from gymnasium.utils.env_checker import check_env as gym_check
            from stable_baselines3.common.env_checker import check_env as sb3_check
            from football_rl.official import checked_config, PitchConfig
            pitch = PitchConfig(**checked_config(Path.cwd())["pitch"])
            gym_check(gym.make("Football1v1-v0", config=pitch, bank="development").unwrapped)
            sb3_check(FootballEnv(pitch, bank="train"), warn=True)
            print("Gymnasium (development) and SB3 (train) passed.")
        else:
            from football_rl.official import main
            main(["preflight", "--output", args.args[0]])
    finally:
        with args.log.open("x") as f:
            json.dump(dict(scenario_constructions=counts, rejected_reserved_attempts=dict(attempts)), f, indent=2)
            f.write("\n")

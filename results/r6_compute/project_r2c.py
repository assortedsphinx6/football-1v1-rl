"""Budget projection for R2c, using the measured smoke clocks in the R6 readback."""

import json
from pathlib import Path
import sys


def project(readback):
    projections = {}
    for slot in ("m1-cpu", "m1-mps"):
        p = readback["cells"][f"{slot}/ppo"]
        s = readback["cells"][f"{slot}/sac"]
        # Warm-up is paid once per long SAC arm. Scaling by Adam batches is conservative
        # about the 512 warm-up transitions in this short pilot.
        training = 4 * (100 * p["train_s"] + (409088 / 3584) * s["train_s"])
        # 4,400 encounters per algorithm, 160 steps per encounter at the ceiling.
        eval_at_observed_lengths = 4400 * (p["eval_s"] + s["eval_s"]) / 32
        eval_ceiling_seconds = 704000 * (
            1 / p["eval_steps_per_s"] + 1 / s["eval_steps_per_s"]
        )
        # Five diagnostic checkpoints at each of eight long arm cells. The short
        # cell residual includes cold init, save, reload, probes and receipt work.
        residual = 20 * sum(
            max(0, r["cell_wall_s"] - r["train_s"] - r["eval_s"]) for r in (p, s)
        )
        subtotal = training + eval_ceiling_seconds + residual
        projections[slot] = dict(
            training_s=training,
            evaluation_smoke_lengths_s=eval_at_observed_lengths,
            evaluation_max_steps_s=eval_ceiling_seconds,
            checkpoint_setup_allowance_s=residual,
            subtotal_s=subtotal,
            planning_1_5x_s=1.5 * subtotal,
            within_21600s_with_margin=(1.5 * subtotal <= 21600),
            max_ppo_work_ratio_vs_smoke=(160 / p["optimizer_steps"]["actor_value"]),
        )
    return projections


if __name__ == "__main__":
    print(json.dumps(project(json.loads(Path(sys.argv[1]).read_bytes())), indent=2))

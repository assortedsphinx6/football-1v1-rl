"""The fixed 240-byte Reactive Feint transition record."""

import struct

import numpy as np


VECTORS = ("attacker", "attacker_v", "keeper", "keeper_v", "ball", "ball_v")
MODES = ("approach", "bait", "reverse", "continue")
EVENTS = ("ongoing", "goal", "save", "interception", "miss", "truncated")
FORMAT = struct.Struct("<H6B28d2f")
TRACE_SIZE = FORMAT.size


def pack_transition(pre, post, pre_mode, post_mode, pre_heading, commanded_heading,
                    action, terminated, truncated):
    vectors = [float(value) for state in (pre, post) for name in VECTORS
               for value in getattr(state, name)]
    flags = int(terminated) | (int(truncated) << 1)
    return FORMAT.pack(
        pre.steps, pre.shot, post.shot, MODES.index(pre_mode), MODES.index(post_mode),
        EVENTS.index(post.outcome), flags,
        pre.time, post.time - pre.time, pre_heading, commanded_heading,
        *vectors, *action,
    )


def iter_records(stream, count=None):
    visited = 0
    while count is None or visited < count:
        encoded = stream.read(TRACE_SIZE)
        if not encoded and count is None:
            break
        if len(encoded) != TRACE_SIZE:
            raise ValueError("Truncated transition record")
        values = FORMAT.unpack(encoded)
        step, pre_shot, post_shot, pre_mode, post_mode, event, flags = values[:7]
        if (pre_shot > 1 or post_shot > 1 or flags > 2 or pre_mode >= len(MODES)
            or post_mode >= len(MODES) or event >= len(EVENTS)):
            raise ValueError("Invalid phase, mode, event or flag in transition record")
        time, elapsed, pre_heading, heading = values[7:11]
        vectors = np.array(values[11:35], dtype=np.float64).reshape(2, 6, 2)
        yield {
            "step": step, "pre_shot": bool(pre_shot), "post_shot": bool(post_shot),
            "pre_mode": MODES[pre_mode], "post_mode": MODES[post_mode],
            "outcome": EVENTS[event], "terminated": bool(flags & 1), "truncated": bool(flags & 2),
            "time": time, "elapsed": elapsed, "pre_heading": pre_heading, "heading": heading,
            "pre_vectors": vectors[0], "post_vectors": vectors[1],
            "action": np.array(values[35:37], dtype=np.float32),
        }
        visited += 1

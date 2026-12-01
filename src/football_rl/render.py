"""Read-only plots and in-memory replays of actual simulator snapshots."""

from io import BytesIO

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle
import numpy as np


def trajectory(config, states, *, label=None):
    c, s = config, states[-1]
    fig = Figure(figsize=(5.6, 4.75), dpi=100, facecolor="#f6f4ec")
    ax = fig.add_axes([0.10, 0.18, 0.83, 0.70], aspect="equal")
    ax.set_facecolor("#225c44")
    for i in range(0, 10, 2):
        ax.axvspan(i * c.length / 10, (i + 1) * c.length / 10, color="#29674b", lw=0)
    for y in (-c.half_width, c.half_width):
        ax.plot([0, c.length], [y, y], color="white", lw=1.3)
    ax.plot([0, 0], [-c.half_width, c.half_width], color="white", lw=1.3)
    for sign in (-1, 1):
        ax.plot(
            [c.length] * 2,
            [sign * c.goal_half_width, sign * c.half_width],
            color="white",
            lw=1.3,
        )
    ax.add_patch(
        Rectangle(
            (c.length, -c.goal_half_width),
            0.9,
            2 * c.goal_half_width,
            ec="#f8e8a1",
            fc="#658680",
            lw=1.5,
        )
    )
    ax.scatter([c.length] * 2, [-c.goal_half_width, c.goal_half_width], s=13, c="white")
    dribble = np.array([frame.attacker for frame in states])
    keepers = np.array([frame.keeper for frame in states])
    ax.plot(*dribble.T, color="#ffe090", lw=2, label="Dribble")
    ax.plot(*keepers.T, color="#a1e6ff", lw=1.4, alpha=0.8)
    first_shot = next((i for i, frame in enumerate(states) if frame.shot), None)
    if first_shot is not None:
        flight = np.array([frame.ball for frame in states[max(0, first_shot - 1) :]])
        ax.plot(*flight.T, color="white", lw=1.7, ls="--", label="Shot")
    ax.add_patch(Circle(s.keeper, radius=c.reach, ec="#a1e6ff", fc="none", lw=1))
    ax.scatter(
        *s.attacker,
        s=80,
        marker="^",
        c="#ffc75e",
        ec="#173a30",
        label="Attacker",
        zorder=4,
    )
    ax.scatter(
        *s.keeper, s=52, marker="s", c="#65c9f4", ec="#173a30", label="Keeper", zorder=4
    )
    ax.scatter(
        *s.ball, s=22, c="white", ec="#173a30", linewidth=0.8, label="Ball", zorder=5
    )
    ax.set(
        xlim=(-0.8, c.length + 1.5),
        ylim=(-c.half_width - 0.7, c.half_width + 0.7),
        xlabel="Distance upfield (m)",
        ylabel="Lateral position (m)",
    )
    ax.tick_params(labelsize=8, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    phase = (
        ("Shot in flight" if s.shot else "Dribbling")
        if s.outcome == "ongoing"
        else s.outcome.title()
    )
    ax.set_title(
        (label + "   ·   " if label else "") + f"{phase}   ·   {s.time:.2f} s",
        loc="left",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        ncol=len(labels),
        frameon=False,
        fontsize=9,
        columnspacing=1.2,
        handlelength=1.4,
    )
    return fig


def _pixels(fig):
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[:, :, :3].copy()


def rgb_frame(config, states):
    return _pixels(trajectory(config, states))


def replay_gif(config, states, *, stride=3, label=None):
    """Render sampled recorded states, retaining reset, release and the terminal frame."""
    from PIL import Image

    indices = set(range(0, len(states), stride)) | {len(states) - 1}
    indices.update(
        i for i in range(1, len(states)) if states[i].shot != states[i - 1].shot
    )
    indices = sorted(indices)
    frames = [
        Image.fromarray(_pixels(trajectory(config, states[: i + 1], label=label)))
        for i in indices
    ]
    durations = [
        max(20, round(1000 * (states[j].time - states[i].time)))
        for i, j in zip(indices, indices[1:])
    ]
    buffer = BytesIO()
    frames[0].save(
        buffer,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=durations + [1000],
        loop=0,
        disposal=1,
    )
    return buffer.getvalue()

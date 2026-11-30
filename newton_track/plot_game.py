"""Top-down storyboard of one Snowfield Rescue round. No display needed.

    npy newton_track/plot_game.py --seed 540 --mode team --out demo/newton_game_seed540_team.png

Plays the round (the real physics, a few minutes) and draws four panels, one at
each rescue and one at the start: the field, the true ice (which the robots
cannot see), the three beacons, every robot's track so far, and who is where.
The referee's truth is drawn; nothing here feeds back into the round.
"""

from __future__ import annotations

import argparse
import math
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fleet_game as fg  # noqa: E402
from fleet_search import ASSEMBLED_WITHIN, FIELD  # noqa: E402

COLORS = ["#d1495b", "#edae49", "#00798c", "#30638e", "#6a4c93", "#3a7d44"]


def play(seed: int, mode: str, robots: int, rules: str = "classic", radio_range: float | None = None):
    game = fg.Game(seed, mode, robots, rules=rules, radio_range=radio_range)
    track, shots = [], []  # track: per 0.2 s, per robot (x, y, down); shots: (label, len(track), rescued so far)
    rescued = 0
    while not game.done:
        game.tick()
        if game.sim.t % 10 == 0:
            track.append([(*game.sim.pose(r)[:2], bool(game.sim.down[r])) for r in range(game.n)])
        now = sum(t is not None for t in game.t_rescued)
        if now > rescued:
            rescued = now
            shots.append((f"rescue {rescued} at {game.sim.t / 50:.0f} s", len(track), [t is not None for t in game.t_rescued]))
    return game, track, shots


def draw(ax, game, track, upto: int, rescued: list, title: str):
    x0, x1, y0, y1 = FIELD
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="#f4f7fa", edgecolor="#8a97a6", lw=1.2))
    for p in game.scenario.patches:
        ax.add_patch(Rectangle((p.x - p.hx, p.y - p.hy), 2 * p.hx, 2 * p.hy, facecolor="#bfe3f5", edgecolor="#6bb3d6", lw=1))
    for k, (bx, by) in enumerate(game.scenario.beacons):
        done = rescued[k]
        ax.add_patch(Circle((bx, by), ASSEMBLED_WITHIN, facecolor="#cdebd0" if done else "none", edgecolor="#3a7d44" if done else "#b0b8c1", lw=1, ls="-" if done else "--"))
        ax.plot(bx, by, marker="*", ms=13, color="#3a7d44" if done else "#222222", zorder=5)
    for r in range(game.n):
        xs = [row[r][0] for row in track[:upto]]
        ys = [row[r][1] for row in track[:upto]]
        ax.plot(xs, ys, color=COLORS[r % len(COLORS)], lw=1.3, alpha=0.85)
        if xs:
            down = track[upto - 1][r][2]
            ax.plot(xs[-1], ys[-1], marker="X" if down else "o", ms=9, color=COLORS[r % len(COLORS)], markeredgecolor="black", zorder=6)
    ax.set_xlim(x0 - 0.8, x1 + 0.8)
    ax.set_ylim(y0 - 1.6, y1 + 0.8)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=540)
    ap.add_argument("--mode", default="team", choices=fg.MODES)
    ap.add_argument("--robots", type=int, default=fg.N_ROBOTS)
    ap.add_argument("--rules", default="classic", choices=tuple(fg.RULES))
    ap.add_argument("--radio-range", type=float, default=None, metavar="M")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    game, track, shots = play(args.seed, args.mode, args.robots, args.rules, args.radio_range)
    res = game.result()
    panels = [("10 s in: the sweep", min(len(track), 50), [False] * game.nb)] + shots
    if len(panels) < 4:
        panels.append((f"end of round, {res['round_s']:.0f} s", len(track), [t is not None for t in game.t_rescued]))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 6.2))
    for ax, (title, upto, rescued) in zip(axes, panels):
        draw(ax, game, track, upto, rescued, title)
    fig.suptitle(
        f"Snowfield Rescue, level {args.seed}, strategy '{args.mode}', {game.n} robots"
        + ("" if args.rules == "classic" else f", {args.rules} rules") + ("" if args.radio_range is None else f", {args.radio_range:g} m radio")
        + f": score {res['score']}  "
        f"({res['rescues']} rescued, {res['robots_lost']} lost, {res['round_s']:.0f} s)\n"
        "stars: buried beacons (green once rescued)   blue: ice the robots cannot see   lines: each robot's track   X: fallen",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out = pathlib.Path(args.out or f"demo/newton_game_seed{args.seed}_{args.mode}" + ("" if args.rules == "classic" else f"_{args.rules}") + ".png")
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}  score {res['score']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

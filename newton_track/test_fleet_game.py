"""Rules of Snowfield Rescue that can be checked without physics. Runs in well under a minute.

    npy newton_track/test_fleet_game.py

Six groups:

  scoring      the points under both sets of rules, and the referee's dig rule: the SAME three
               robots, each with the beacon as its task, each holding still within 1.7 m for the
               whole dig; the staged cases the evaluation found the old referee too lenient on
  level        beacon placement, and that a level is fleet_search's field for the same seed
  transceiver  every beacon in range, none beyond, none that is rescued, no names, same noise
  paths        `path_len`: the planner's own route round mapped ice, as a distance
  allocation   `allocate` on hand-built tables: who goes where with 6, 5, 4, 3 standing, ties,
               stickiness, swaps, losses; mapped ice in the way; a member that says it is not
               getting there; `near3`; and that robots computing it independently agree
  agents       `GameAgent`: filing reports under beacons, the referee's notice, the shared map of
               reported ice, and whole rounds on point robots (`KinematicSim`) in which every
               robot's allocation is compared with every other's at every tick, including a round
               with a robot that cannot move, a round on the hard rules, and a round on a 5 m radio

The last group moves robots, but with no physics: it tests the rules, not the walking.
"""

from __future__ import annotations

import itertools
import math
import pathlib
import random
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fleet_game as fg  # noqa: E402
import fleet_search as fs  # noqa: E402
from fleet_game import ASSOC, SWAP, Game, GameAgent, GameScenario, MultiTransceiver, Said, Track, allocate, path_len  # noqa: E402
from fleet_search import POLICY_HZ, SENSE_RANGE  # noqa: E402

RESULTS = []


def check(name: str, ok, detail: str = ""):
    RESULTS.append(bool(ok))
    print(f"  {'ok  ' if ok else 'FAIL'} {name}{'  [' + detail + ']' if detail else ''}")


# -- scoring ------------------------------------------------------------------


def staged(n=6, seed=500, clock=None, rules="classic", mode="team") -> Game:
    """A game on point robots with everybody parked far from every beacon."""
    g = Game(seed, mode, n, clock, kinematic=True, rules=rules)
    for r in range(n):
        away(g, r)
    return g


def put(g: Game, r: int, beacon: int, d: float, bearing: float = 0.0, role: str = "hold", task="same"):
    """Stand robot `r` at distance `d` from a beacon, with that beacon as its task (or `task`: another beacon's index, or None).
    It is placed, not walked there, so it has no history of moving."""
    b = g.scenario.beacons[beacon]
    g.sim._p[r] = (b[0] + d * math.cos(bearing), b[1] + d * math.sin(bearing), 0.0)
    g.agents[r].role = role
    k = beacon if task == "same" else task
    g.agents[r].task = None if k is None else Track(*g.scenario.beacons[k], 0.0, r, 0, r, found=True)
    g._xy[r].clear()


def away(g: Game, r: int):
    g.sim._p[r] = (-20.0 - r, -20.0, 0.0)
    g.agents[r].role = "sweep"
    g.agents[r].task = None
    g._xy[r].clear()


def referee(g: Game, ticks: int):
    for _ in range(ticks):
        g.t += 1
        g._referee()


def test_scoring():
    print("scoring")
    g = staged()
    g.t_rescued = [30 * 50, 60 * 50, int(100.4 * 50)]
    check("three rescues at 100.4 s of 180: 300 + 79", g.score()["score"] == 379, str(g.score()))
    g.sim.down[1] = True
    check("...and one robot lost: 349", g.score()["score"] == 349)
    g = staged()
    g.t_rescued = [30 * 50, None, 60 * 50]
    check("two rescues: 200, no time bonus", g.score() == {"score": 200, "rescues": 2, "time_bonus": 0, "robots_lost": 0}, str(g.score()))
    g = staged()
    g.sim.down[:3] = True
    check("no rescue, three lost: -90", g.score()["score"] == -90)
    g = staged()
    g.t_rescued = [50, 100, 180 * 50]
    check("third rescue on the last tick: 300 + 0", g.score()["score"] == 300)

    # the dig
    dig = g.dig_ticks
    check("a dig is 250 ticks", dig == 250)
    g = staged()
    for r in range(3):
        put(g, r, 0, 1.6, 2.1 * r)
    referee(g, dig - 1)
    check("three holding within 1.7 m for 4.98 s: not yet", g.t_rescued[0] is None)
    referee(g, 1)
    check("...for 5 s: rescued", g.t_rescued[0] == dig)
    check("the referee tells the three who dug, nobody else", g._notice == [True, True, True, False, False, False], str(g._notice))
    check("the round goes on", not g.done)

    g = staged()
    for r in range(3):
        put(g, r, 0, 1.0, 2.1 * r)
    referee(g, dig - 10)
    g.agents[2].role = "converge"  # one stops holding for a tick
    referee(g, 1)
    g.agents[2].role = "hold"
    referee(g, dig - 1)
    check("a break in the hold restarts the five seconds", g.t_rescued[0] is None)
    referee(g, 1)
    check("...which then run to the end", g.t_rescued[0] is not None)

    g = staged()
    put(g, 0, 0, 1.0), put(g, 1, 0, 1.0, 2.0), put(g, 2, 0, 1.75, 4.0)
    referee(g, dig + 5)
    check("the third at 1.75 m does not count", g.t_rescued[0] is None)
    g = staged()
    put(g, 0, 0, 1.0), put(g, 1, 0, 1.0, 2.0)
    referee(g, dig + 5)
    check("two robots never dig anyone out", g.t_rescued[0] is None)
    g = staged()
    for r in range(3):
        put(g, r, 0, 1.0, 2.1 * r)
    g.sim.down[2] = True
    referee(g, dig + 5)
    check("a fallen robot is not a digger", g.t_rescued[0] is None)
    g = staged()
    for r in range(3):
        put(g, r, 0, 1.0, 2.1 * r, role="converge" if r == 0 else "hold")
    referee(g, dig + 5)
    check("a robot walking through is not a digger", g.t_rescued[0] is None)

    g = staged()
    for r in range(6):
        put(g, r, r // 3, 1.0, 2.1 * r)
    referee(g, dig)
    check("six robots dig two at once", g.t_rescued[0] == dig and g.t_rescued[1] == dig and g.t_rescued[2] is None)
    for r in range(3):
        put(g, r, 2, 1.0, 2.1 * r)
    referee(g, dig)
    check("all three out: the round ends there", g.done and g.ended == "all rescued" and g.result()["round_s"] == 10.0, str(g.ended))
    check("...scored 300 + 170", g.score()["score"] == 470, str(g.score()))

    g = staged(n=4)
    g.sim.down[:2] = True
    referee(g, 1)
    check("fewer than three standing ends the round", g.done and g.ended == "fewer than three standing")
    g = staged(clock=1.0)
    referee(g, 49)
    done_early = g.done
    referee(g, 1)
    check("the clock ends the round", not done_early and g.done and g.ended == "clock")

    print("scoring: what counts as a dig (the cases the old referee accepted)")
    g = staged()
    for r in (0, 1, 2):
        put(g, r, 0, 1.0, 2.1 * r)
    referee(g, 125)
    away(g, 2), put(g, 3, 0, 1.0, 4.2)  # robot 2 walks off and robot 3 parks, on the same tick
    referee(g, 60)
    away(g, 1), put(g, 4, 0, 1.0, 2.1)
    referee(g, 65)
    check("always three holding for 5 s, but not the same three (0,1,2 then 0,1,3 then 0,3,4): no rescue", g.t_rescued[0] is None)
    referee(g, dig - 65 - 1)
    not_yet = g.t_rescued[0] is None
    referee(g, 1)
    check("...rescued when the last three have each held for 5 s, and credited to them", not_yet and g.t_rescued[0] == 185 + dig and g.rescued_by[0] == [0, 3, 4], f"{g.t_rescued[0]} {g.rescued_by[0]}")

    g = staged()
    for r in (0, 1, 2):
        put(g, r, 0, 1.0, 2.1 * r, task=None)
    referee(g, dig + 5)
    check("three robots standing on a beacon they know nothing of are not digging", g.t_rescued[0] is None)
    g = staged()
    put(g, 0, 0, 1.0), put(g, 1, 0, 1.0, 2.1), put(g, 2, 0, 1.0, 4.2, task=1)
    referee(g, dig + 5)
    check("nor is a robot whose task is another beacon", g.t_rescued[0] is None)

    g = staged(mode="swarm")
    for r in (3, 4, 5):
        put(g, r, 0, 1.2, 1.05 * r)
    referee(g, 100)
    for r in (0, 1, 2):
        put(g, r, 0, 1.2, 1.05 * r)
    referee(g, dig - 100)
    check("six holding at one beacon: the dig is the three that have held longest", g.rescued_by[0] == [3, 4, 5], str(g.rescued_by[0]))
    check("...and only those three are told", [r for r in range(6) if g._notice[r]] == [3, 4, 5], str(g._notice))
    g = staged(mode="swarm")
    for r in range(6):
        put(g, r, 0, 1.2, 1.05 * r)
    referee(g, dig)
    check("six that parked on the same tick: three are told, the lower ids", [r for r in range(6) if g._notice[r]] == [0, 1, 2], str(g._notice))

    def pacing(speed: float, ticks: int) -> Game:
        g = staged()
        for r in (0, 1, 2):
            put(g, r, 0, 0.5, 2.1 * r)
        for _ in range(ticks):
            g.sim._p[0][0] += speed / POLICY_HZ * (1 if (g.t // 50) % 2 == 0 else -1)  # to and fro, turning every second
            g.t += 1
            g._referee()
        return g

    check("a robot labelled 'hold' that paces at 1 m/s inside the circle is not holding", pacing(1.0, 3 * dig).t_rescued[0] is None)
    check("...nor at walking pace, 0.41 m/s", pacing(0.41, 3 * dig).t_rescued[0] is None)
    check("...one stepping back to its mark at 0.1 m/s is", pacing(0.1, dig).t_rescued[0] == dig)
    check("the line is HOLD_STEP in half a second", 0.1 * 0.5 < fg.HOLD_STEP < 0.41 * 0.5, f"{fg.HOLD_STEP} m")
    g = staged()
    for r in (0, 1, 2):
        put(g, r, 0, 1.0, 2.1 * r)
    g._cmd[0] = (0.5, 0.0, 0.0)
    referee(g, dig + 5)
    check("a robot labelled 'hold' whose legs are told to walk is not holding", g.t_rescued[0] is None)
    g._cmd[0] = (fg.HOLD_CMD, 0.0, 0.0)
    referee(g, dig)
    check("...the station-keeping crawl is allowed", g.t_rescued[0] is not None)

    print("scoring: the hard rules")
    g = staged(rules="hard")
    hard_dig = g.dig_ticks
    check("a dig is 25 s; four victims; the 180 s clock as before", hard_dig == 1250 and g.nb == 4 and g.clock_s == 180.0, f"{hard_dig} {g.nb} {g.clock_s}")
    for r in range(3):
        put(g, r, 0, 1.0, 2.1 * r)
    referee(g, hard_dig - 1)
    not_yet = g.t_rescued[0] is None
    referee(g, 1)
    check("three holding for 24.98 s: not yet; for 25 s: rescued", not_yet and g.t_rescued[0] == hard_dig)
    check("a rescue at 25 s of 180 is worth 86.1", g.score() == {"score": 86.1, "rescues": 1, "time_bonus": 0, "robots_lost": 0, "rescue_points": [86.1]}, str(g.score()))
    check("100 at once, 50 at half time, nothing at the clock or after", [fg.rescue_points(t, 180.0) for t in (0, 90, 180, 200)] == [100.0, 50.0, 0.0, 0.0])
    g = staged(rules="hard")
    g.t_rescued = [30 * 50, 90 * 50, 60 * 50, 135 * 50]
    check("rescues at 30, 60, 90 and 135 s: 83.3 + 66.7 + 50 + 25, and no bonus for finishing", g.score()["score"] == 225.0 and g.score()["time_bonus"] == 0, str(g.score()))
    g.sim.down[4] = True
    check("...less 30 for a robot lost", g.score()["score"] == 195.0)
    late = staged(rules="hard")
    late.t_rescued = [30 * 50, 120 * 50, 90 * 50, 135 * 50]
    check("every rescue's time counts, not only the last: the second a minute later costs 33.3", abs(g.score()["score"] + 30 - late.score()["score"] - 33.3) < 0.11, str(late.score()))
    g = staged(rules="hard")
    g.t_rescued = [30 * 50, None, None, None]
    check("a victim left buried is worth nothing", g.score()["score"] == 83.3)
    g = staged()
    g.t_rescued = [30 * 50, 60 * 50, 90 * 50]
    check("the classic rules are untouched: the same round scores 300 + 90", g.score() == {"score": 390, "rescues": 3, "time_bonus": 90, "robots_lost": 0}, str(g.score()))
    check("...and its dig is 5 s", g.dig_ticks == 250 and g.rules.name == "classic")


# -- the level ----------------------------------------------------------------


def test_level():
    print("level")
    seeds = list(range(500, 540)) + list(range(10000, 10200))
    worst_apart, worst_ice, same, inside, three = math.inf, math.inf, True, True, True
    for seed in seeds:
        g = GameScenario.sample(seed, 6)
        s = fs.Scenario.sample(seed, 6)
        same &= g.patches == s.patches and g.beacons[0] == s.beacon and g.starts == s.starts
        three &= len(g.beacons) == 3
        for a, b in itertools.combinations(g.beacons, 2):
            worst_apart = min(worst_apart, math.hypot(a[0] - b[0], a[1] - b[1]))
        for b in g.beacons:
            inside &= 1.0 <= b[0] <= 11.0 and 5.0 <= b[1] <= 13.0
            for p in g.patches:
                worst_ice = min(worst_ice, max(abs(b[0] - p.x) - p.hx, abs(b[1] - p.y) - p.hy))
    check(f"three beacons on each of {len(seeds)} levels", three)
    check("no two closer than 4 m", worst_apart >= 4.0, f"closest pair {worst_apart:.2f} m")
    check("none within 1.6 m of ice", worst_ice > 1.6, f"closest {worst_ice:.2f} m")
    check("all inside the single beacon's box", inside)
    check("ice, start line and first beacon are fleet_search's for the same seed", same)
    a, b = GameScenario.sample(507, 6), GameScenario.sample(507, 4)
    check("the level does not depend on team size (only the start line does)", a.beacons == b.beacons and a.patches == b.patches and len(b.starts) == 4)
    check("the same seed gives the same level", GameScenario.sample(507, 6).beacons == a.beacons)
    four_ok, prefix, redrawn = True, 0, []
    for seed in list(range(500, 600)) + list(range(700, 720)) + list(range(800, 840)):
        g3, g4 = GameScenario.sample(seed, 6, 3), GameScenario.sample(seed, 6, 4)
        four_ok &= len(g4.beacons) == 4 and all(math.hypot(a2[0] - b2[0], a2[1] - b2[1]) >= 4.0 for a2, b2 in itertools.combinations(g4.beacons, 2))
        four_ok &= all(not p.contains(*b2, margin=fg.BEACON_ICE_MARGIN) for b2 in g4.beacons for p in g4.patches) and g4.patches == g3.patches
        if g4.beacons[:3] == g3.beacons:
            prefix += 1
        else:
            redrawn.append(seed)
    check("hard rules: four beacons on every level 500-599, 700-719, 800-839, 4 m apart, off ice, same ice", four_ok)
    check("...the first three are the classic level's, except where the fourth had no room and beacons 2-4 were drawn again",
          prefix + len(redrawn) == 160 and all(GameScenario.sample(s2, 6, 4).beacons[0] == GameScenario.sample(s2, 6, 3).beacons[0] for s2 in redrawn), f"redrawn on {redrawn}")


# -- the transceiver ----------------------------------------------------------


def test_transceiver():
    print("transceiver")
    beacons = [(3.0, 8.0), (8.0, 8.0), (5.5, 12.5)]
    tx = MultiTransceiver(beacons, 7)
    check("out of range of all: nothing", tx.read(5.5, 2.0) == [])
    got = tx.read_tagged(3.5, 8.0)
    check("hears the one within 2 m", [k for _, _, k in got] == [0], str(got))
    mid = MultiTransceiver([(3.0, 8.0), (6.0, 8.0)], 7).read_tagged(4.6, 8.0)
    check("hears two at once, nearest first", [k for _, _, k in mid] == [1, 0] and mid[0][0] <= mid[1][0], str([(round(r, 2), k) for r, _, k in mid]))
    plain = MultiTransceiver([(3.0, 8.0), (6.0, 8.0)], 7).read(4.6, 8.0)
    check("what a robot gets carries no beacon name", all(len(e) == 2 and isinstance(e[0], float) and len(e[1]) == 2 for e in plain))
    check("a rescued beacon is silent", [k for _, _, k in MultiTransceiver([(3.0, 8.0), (6.0, 8.0)], 7).read_tagged(4.6, 8.0, off={1})] == [0])
    edge_in = MultiTransceiver([(0.0, 0.0)], 1).read(1.999, 0.0)
    edge_out = MultiTransceiver([(0.0, 0.0)], 1).read(2.001, 0.0)
    check("range is 2 m", len(edge_in) == 1 and edge_out == [])

    # the same noise as the single-beacon transceiver, draw for draw
    one, old = MultiTransceiver([(4.0, 9.0)], 11), fs.Transceiver((4.0, 9.0), 11)
    rng = np.random.default_rng(0)
    same = True
    for _ in range(500):
        x, y = rng.uniform(2.0, 6.0), rng.uniform(7.0, 11.0)
        a, b = one.read(x, y), old.read(x, y)
        same &= (a == [] and b is None) or (len(a) == 1 and b is not None and abs(a[0][0] - b[0]) < 1e-12 and abs(a[0][1][0] - b[1][0]) < 1e-12)
    check("with one beacon it is fleet_search.Transceiver draw for draw (500 reads)", same)

    # the stream does not depend on what is switched off or on who is in range
    t1, t2 = MultiTransceiver(beacons, 3), MultiTransceiver(beacons, 3)
    t1.read(3.2, 8.1), t2.read(3.2, 8.1, off={0})
    t1.read(0.0, 0.0), t2.read(8.1, 8.1)
    check("the noise stream does not depend on who hears what", t1.read(5.0, 12.0) == t2.read(5.0, 12.0))

    err_near, err_far = [], []
    tx = MultiTransceiver([(0.0, 0.0)], 5)
    for _ in range(2000):
        for d, bucket in ((0.3, err_near), (1.9, err_far)):
            _r, est = tx.read(d, 0.0)[0]
            bucket.append(math.hypot(*est))
    check("estimates sharpen with range", np.mean(err_near) < 0.02 and 0.2 < np.mean(err_far) < 0.5,
          f"mean error {np.mean(err_near):.3f} m at 0.3 m, {np.mean(err_far):.2f} m at 1.9 m, worst {max(err_far):.2f} m")  # fmt: skip
    # what ASSOC has to get right: two estimates of one beacon are filed together, estimates of two beacons apart
    one, two = MultiTransceiver([(0.0, 0.0)], 6), MultiTransceiver([(0.0, 0.0), (4.0, 0.0)], 6)
    same_max, other_min = 0.0, math.inf
    for _ in range(3000):
        p, q = one.read(1.9, 0.0)[0][1], one.read(-1.9, 0.0)[0][1]  # the same beacon from opposite sides, at the edge of range
        same_max = max(same_max, math.hypot(p[0] - q[0], p[1] - q[1]))
        both = two.read_tagged(2.0, 0.0)  # two beacons 4 m apart heard from midway, both at the edge
        if len(both) == 2:
            other_min = min(other_min, math.hypot(both[0][1][0] - both[1][1][0], both[0][1][1] - both[1][1][1]))
    check("3000 pairs of worst-case estimates of ONE beacon are within ASSOC of each other", same_max < ASSOC, f"furthest apart {same_max:.2f} m, ASSOC {ASSOC}")
    check("3000 pairs of worst-case estimates of TWO beacons 4 m apart are not", other_min > ASSOC, f"closest {other_min:.2f} m")


# -- path length ----------------------------------------------------------------


def test_paths():
    print("paths: how far a robot has to walk")
    ice = [(5.0, 5.0, fs.HAZARD_RADIUS)]
    check("nothing mapped: the straight line", path_len((0.0, 0.0), (3.0, 4.0)) == 5.0)
    check("ice mapped off the line: the straight line", abs(path_len((0.0, 0.0), (0.0, 10.0), ice) - 10.0) < 1e-9)
    d = path_len((5.0, 0.0), (5.0, 10.0), ice)
    check("ice on the line: further than the straight line", 10.3 < d < 13.0, f"{d:.2f} m for 10 m")
    planned = fs.plan_path((5.0, 0.0), (5.0, 10.0), fs.keep_out_discs((5.0, 10.0), ice))
    legs = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip([(5.0, 0.0)] + planned, planned))
    check("...by exactly the planner's own route", abs(d - legs) < 1e-9 and len(planned) > 1, f"{len(planned)} legs")
    check("...whose first leg is where route() sends the robot", fs.route((5.0, 0.0), (5.0, 10.0), ice) == planned[0])
    check("the same answer with and without the cache", path_len((5.0, 0.0), (5.0, 10.0), ice, cached=False) == d)
    beside = path_len((5.0, 0.0), (5.0, 6.6), ice)  # a beacon 1.6 m from the hazard's centre, inside its keep-out zone
    check("a beacon beside mapped ice can be walked to", 6.6 < beside < 12.0, f"{beside:.2f} m")
    ring = [(5.0 + 2.2 * math.cos(a), 5.0 + 2.2 * math.sin(a), fs.HAZARD_RADIUS) for a in np.arange(8) * math.pi / 4]
    boxed = path_len((5.0, 5.0), (5.0, 12.0), ring)
    check("no way out through the mapped ice: the straight line plus NO_WAY_M", abs(boxed - 7.0 - fg.NO_WAY_M) < 1e-9, f"{boxed:.1f}")


# -- the allocation rule ------------------------------------------------------

LINE = {r: Said(1.0 + 2.0 * r, 6.0) for r in range(6)}  # six robots abreast in their lanes at y = 6


def near3_reference(robots: dict, beacons: list) -> dict:
    """The evaluator's baseline as it wrote it (evaluator/run_baseline.py), to hold `allocate(..., "near3")` to."""
    ids = sorted(robots)
    nb = len(beacons)
    saying = {k: [r for r in ids if robots[r].task == k] for k in range(nb)}
    rank = sorted(range(nb), key=lambda k: (-min(len(saying[k]), 3), k))
    teams, taken = {}, set()
    for k in rank[: len(ids) // 3]:
        near = lambda r: (math.hypot(robots[r].x - beacons[k][0], robots[r].y - beacons[k][1]), r)  # noqa: E731
        team = sorted((r for r in saying[k] if r not in taken), key=near)[:3]
        free = sorted((r for r in ids if r not in taken and r not in team and robots[r].task is None), key=near)
        team += free[: 3 - len(team)]
        if len(team) < 3:
            other = sorted((r for r in ids if r not in taken and r not in team), key=near)
            team += other[: 3 - len(team)]
        teams[k] = team
        taken.update(team)
    out = {r: (None, False) for r in robots}
    for k, members in teams.items():
        if not members:
            continue
        near = lambda r: (math.hypot(robots[r].x - beacons[k][0], robots[r].y - beacons[k][1]), r)  # noqa: E731
        leading = [r for r in members if robots[r].lead and robots[r].task == k]
        lead = min(leading) if leading else min(members, key=near)
        for r in members:
            out[r] = (k, r == lead)
    return out


def teams_of(alloc: dict) -> dict:
    out = {}
    for r, (k, _lead) in alloc.items():
        out.setdefault(k, []).append(r)
    return {k: sorted(v) for k, v in out.items()}


def lead_of(alloc: dict, k: int):
    leads = [r for r, (kk, lead) in alloc.items() if kk == k and lead]
    return leads[0] if len(leads) == 1 else leads


def said(alloc: dict, table: dict, parked=()) -> dict:
    """The table after every robot has announced what `alloc` gave it."""
    return {r: Said(table[r].x, table[r].y, alloc[r][0], alloc[r][1], r in parked, table[r].blocked) for r in table}


def test_allocation():
    print("allocation: who goes where")
    A, B, C = (3.8, 8.0), (9.6, 9.0), (1.5, 12.0)

    a = allocate(LINE, [A], False)
    check("one beacon, six robots: the three nearest dig, three search", teams_of(a) == {0: [0, 1, 2], None: [3, 4, 5]}, str(teams_of(a)))
    check("the nearest of them leads (robot 1 at 2.15 m; robot 2 is at 2.33 m)", lead_of(a, 0) == 1, f"lead {lead_of(a, 0)}")

    a2 = allocate(LINE, [A, B], False)
    check("two beacons, six robots: two teams of three", teams_of(a2) == {0: [0, 1, 2], 1: [3, 4, 5]}, str(teams_of(a2)))
    check("each team has exactly one lead", isinstance(lead_of(a2, 0), int) and isinstance(lead_of(a2, 1), int))

    # both beacons want robots 2 and 3. "The older takes its three nearest" gives {1, 2, 3} and leaves
    # the other dig waiting for robot 0 from 6.3 m; the split that starts both digs soonest does not
    close = [(5.0, 8.0), (7.0, 8.0)]
    a3 = allocate(LINE, close, False)
    check("two beacons want the same robots: the split that starts both digs soonest",
          teams_of(a3) == {0: [0, 1, 2], 1: [3, 4, 5]}, str(teams_of(a3)))  # fmt: skip
    # dev seed 500 at 41.7 s. Robots 3, 4, 5 are on the far-right beacon; robot 3 was called from 7.5 m, and
    # has to pass mapped ice. A second beacon is heard top left, 3.6 m from robot 3 and 5.4 m from robot 2,
    # who is free and by now nearer the first beacon than robot 3 is. Filling the new team from the free
    # robots kept both walking past each other; the dig teams stood 21 and 27 s later.
    crossed = {0: Said(1.0, 11.7), 1: Said(3.6, 9.7), 2: Said(6.4, 7.3), 3: Said(4.2, 8.1, 0), 4: Said(9.9, 10.7, 0), 5: Said(10.9, 11.4, 0, True)}
    a3b = allocate(crossed, [(11.0, 12.3), (3.1, 11.55)], False)
    check("a second call re-deals robots still walking to the first, if that starts the digs sooner",
          teams_of(a3b) == {0: [2, 4, 5], 1: [0, 1, 3]}, str(teams_of(a3b)))  # fmt: skip
    crossed[3] = Said(4.2, 8.1, 0, False, True)
    a3c = allocate(crossed, [(11.0, 12.3), (3.1, 11.55)], False)
    check("...but never one that is parked on its beacon", teams_of(a3c) == {0: [3, 4, 5], 1: [0, 1, 2]}, str(teams_of(a3c)))
    a4 = allocate(LINE, [A, B, C], True)
    check("three beacons, six robots: two digs, the third waits its turn", teams_of(a4) == {0: [0, 1, 2], 1: [3, 4, 5]}, str(teams_of(a4)))

    print("allocation: stickiness and swaps")
    t1 = said(a, LINE)
    moved = dict(t1)
    moved[3] = Said(4.5, 7.8)  # robot 3, searching, is now 0.73 m away; robot 0, on the team, is 4.69 m away
    moved[0] = Said(0.2, 5.0, 0)
    a5 = allocate(moved, [A], False)
    check("a free robot that would start the dig much sooner than a member still walking takes its place", teams_of(a5) == {0: [1, 2, 3], None: [0, 4, 5]}, str(teams_of(a5)))
    a5b = allocate(said(a5, moved), [A], False)
    check("...and it does not swap back", teams_of(a5b) == teams_of(a5))
    near_miss = dict(t1)
    near_miss[3] = Said(3.0, 7.0)  # 1.28 m away, and robot 0 has walked to 2.83 m
    near_miss[0] = Said(1.4, 6.5, 0)
    gain = math.hypot(1.4 - A[0], 6.5 - A[1]) - math.hypot(LINE[2].x - A[0], LINE[2].y - A[1])  # the dig would wait for robot 2 instead
    a6 = allocate(near_miss, [A], False)
    check(f"the dig would start only {gain:.2f} m sooner, under SWAP: the member keeps its place", 0 < gain < SWAP and teams_of(a6) == {0: [0, 1, 2], None: [3, 4, 5]}, str(teams_of(a6)))
    parked = dict(moved)
    parked[0] = Said(1.0, 6.2, 0, False, True)
    a7 = allocate(parked, [A], False)
    check("a member that has parked is never swapped out", teams_of(a7) == {0: [0, 1, 2], None: [3, 4, 5]}, str(teams_of(a7)))
    lead_kept = dict(t1)
    lead_kept[2] = Said(3.9, 7.9, 0)  # robot 2 is now nearest, but robot 1 has said it leads
    a8 = allocate(lead_kept, [A], False)
    check("the lead is whoever says it is leading, not whoever is nearest now", lead_of(a8, 0) == 1)
    both = dict(lead_kept)
    both[2] = Said(3.9, 7.9, 0, True)
    check("two robots both say they lead: the lower id does", lead_of(allocate(both, [A], False), 0) == 1)
    nobody = {r: Said(v.x, v.y, v.task, False, v.parked) for r, v in lead_kept.items()}
    check("nobody says it leads (the lead fell): the nearest member does", lead_of(allocate(nobody, [A], False), 0) == 2)

    # work in progress outranks age
    b_first = {r: Said(LINE[r].x, LINE[r].y, 1 if r in (3, 4, 5) else None) for r in range(5)}  # five standing, robots 3, 4 on beacon 1
    a9 = allocate(b_first, [A, B], False)
    check("five standing: the beacon with robots on it keeps its dig, though the other is older", teams_of(a9)[1] == [2, 3, 4] and 0 not in teams_of(a9), str(teams_of(a9)))

    print("allocation: five, four, three standing")
    five = {r: LINE[r] for r in range(5)}
    a10 = allocate(five, [A, B], False)
    check("five standing, two beacons, one still unknown: one dig, two search", teams_of(a10) == {0: [0, 1, 2], None: [3, 4]}, str(teams_of(a10)))
    a11 = allocate(five, [A, B], True)
    check("...all beacons known: the two spare wait at the second beacon", teams_of(a11) == {0: [0, 1, 2], 1: [3, 4]}, str(teams_of(a11)))
    after = {r: Said(five[r].x, five[r].y, 0 if r in (3, 4) else None, False, r in (3, 4)) for r in five}
    a12 = allocate(after, [B], True)  # A rescued: B is now the oldest, with robots 3 and 4 parked on it
    check("...and when the first dig is done, only the nearest free robot has to walk over", teams_of(a12) == {0: [2, 3, 4], None: [0, 1]}, str(teams_of(a12)))
    four = {r: LINE[r] for r in (0, 2, 3, 5)}
    a13 = allocate(four, [A, B], False)
    check("four standing: three dig the older beacon, one searches", teams_of(a13) == {0: [0, 2, 3], None: [5]}, str(teams_of(a13)))
    three = {r: LINE[r] for r in (0, 3, 5)}
    a14 = allocate(three, [B, A], False)
    check("three standing: all three on the older beacon, nobody left to search", teams_of(a14) == {0: [0, 3, 5]}, str(teams_of(a14)))
    two = {r: LINE[r] for r in (0, 3)}
    check("two standing: no dig can be staffed, they search", teams_of(allocate(two, [A], False)) == {None: [0, 3]})

    print("allocation: losses")
    digging = said(a2, LINE, parked=(0, 1, 2, 3, 4, 5))
    lost = {r: s for r, s in digging.items() if r != 4}  # robot 4 fell at beacon B
    a15 = allocate(lost, [A, B], False)
    check("a robot lost from one of two digs: the full team digs on, the other two go back to searching",
          teams_of(a15) == {0: [0, 1, 2], None: [3, 5]}, str(teams_of(a15)))  # fmt: skip
    a16 = allocate(lost, [A, B], True)
    check("...or wait at their beacon if there is nothing left to find", teams_of(a16) == {0: [0, 1, 2], 1: [3, 5]}, str(teams_of(a16)))
    lost_a = {r: s for r, s in digging.items() if r != 1}  # robot 1 fell at beacon A instead
    a17 = allocate(lost_a, [A, B], False)
    check("the dig that is still whole is the one that goes on, older or not", teams_of(a17) == {1: [3, 4, 5], None: [0, 2]}, str(teams_of(a17)))
    one_dig = said(a, LINE)
    short = {r: s for r, s in one_dig.items() if r != 1}
    a18 = allocate(short, [A], False)
    check("a robot lost from the only dig: the nearest searcher fills in", teams_of(a18) == {0: [0, 2, 3], None: [4, 5]}, str(teams_of(a18)))
    four_said = {0: Said(4.0, 7.0, 0, True, True), 2: Said(5.0, 8.5, 0, False, True), 3: Said(9.0, 8.0, 1, True, True), 5: Said(10.0, 9.5, 1, False, True)}
    a19 = allocate(four_said, [A, B], True)
    check("two digs each a robot short, four standing: the older is filled from the other", teams_of(a19)[0] == [0, 2, 3] and teams_of(a19)[1] == [5], str(teams_of(a19)))
    crowd = {r: Said(LINE[r].x, LINE[r].y, 0, False, r in (0, 1)) for r in range(4)}
    crowd.update({4: LINE[4], 5: LINE[5]})
    a20 = allocate(crowd, [A], False)
    check("four robots answered one call: the parked and the nearer stay", teams_of(a20)[0] == [0, 1, 2], str(teams_of(a20)))

    print("allocation: mapped ice in the way")
    T = {0: Said(6.0, 6.5), 1: Said(5.0, 11.0), 2: Said(7.0, 11.0), 3: Said(9.9, 10.0), 4: Said(1.0, 1.0), 5: Said(11.0, 1.0)}
    G = [(6.0, 10.0)]
    wall = [(6.0, 8.2, fs.HAZARD_RADIUS)]  # between robot 0 and the beacon
    walk0, walk3 = path_len((6.0, 6.5), G[0], wall), path_len((9.9, 10.0), G[0], wall)
    h0 = allocate(T, G, False)
    check("no ice mapped: robot 0, 3.5 m below the beacon, is on the team", teams_of(h0)[0] == [0, 1, 2], str(teams_of(h0)))
    h1 = allocate(T, G, False, hazards=wall)
    check(f"ice mapped between them: its walk is {walk0:.1f} m, and robot 3 with {walk3:.1f} m of clear snow goes instead",
          walk0 > walk3 + SWAP and teams_of(h1)[0] == [1, 2, 3], str(teams_of(h1)))  # fmt: skip
    going = said(h0, T)
    h2 = allocate(going, G, False, hazards=wall)
    check("...also when robot 0 was already on its way and the ice has only now been reported", teams_of(h2)[0] == [1, 2, 3], str(teams_of(h2)))
    h3 = allocate(said(h2, going), G, False, hazards=wall)
    check("...and the new team stays", teams_of(h3) == teams_of(h2))
    check("ice that is nowhere near changes nothing", allocate(T, G, False, hazards=[(2.0, 3.0, fs.HAZARD_RADIUS)]) == h0)
    check("`swarm` and `near3` do not look at the map", allocate(T, G, False, "near3", hazards=wall) == allocate(T, G, False, "near3")
          and allocate(T, G, False, "swarm", hazards=wall) == allocate(T, G, False, "swarm"))  # fmt: skip

    print("allocation: a member that is not getting there")
    # Level 599 at 50 s, as the evaluator traced it. Robots 2 and 3 are parked at the last beacon; robot 5 turns to and
    # fro between two mapped hazards 5 m from it; robots 0, 1 and 4 have nothing to do and none is a metre nearer.
    B599 = [(5.07, 12.81)]
    H599 = [(9.15, 8.25, fs.HAZARD_RADIUS), (8.74, 11.83, fs.HAZARD_RADIUS)]
    T599 = {0: Said(1.1, 9.2), 1: Said(2.7, 8.3), 2: Said(4.0, 12.1, 0, False, True), 3: Said(5.0, 12.6, 0, True, True), 4: Said(7.6, 7.2), 5: Said(9.5, 10.1, 0)}
    s0 = allocate(T599, B599, True, hazards=H599)
    check("level 599: by distance alone the stuck robot keeps its place (nobody is a metre nearer)", teams_of(s0)[0] == [2, 3, 5], str(teams_of(s0)))
    stuck = dict(T599)
    stuck[5] = Said(9.5, 10.1, 0, False, False, frozenset({0}))
    s1 = allocate(stuck, B599, True, hazards=H599)
    check("...once it says it is not getting there, the nearest idle robot takes its place", teams_of(s1) == {0: [1, 2, 3], None: [0, 4, 5]}, str(teams_of(s1)))
    s2 = allocate(said(s1, stuck, parked=(2, 3)), B599, True, hazards=H599)
    check("...and the dig is not handed back to it", teams_of(s2) == teams_of(s1), str(teams_of(s2)))
    moved = said(s1, stuck, parked=(2, 3))
    moved[1] = Said(4.5, 11.0, 0)  # the replacement is nearly there; the blocked robot is still nearer than robot 0 or 4
    check("...nor when the replacement arrives", teams_of(allocate(moved, B599, True, hazards=H599))[0] == [1, 2, 3])
    only = {r: stuck[r] for r in (2, 3, 5)}
    check("with nobody else standing it is still the third digger", teams_of(allocate(only, B599, True, hazards=H599)) == {0: [2, 3, 5]})
    two = dict(stuck)
    two[5] = Said(9.5, 10.1, None, False, False, frozenset({0}))
    s3 = allocate(two, [B599[0], (10.5, 6.0)], True, hazards=H599)
    check("blocked from one beacon, it is still picked for another", 5 in teams_of(s3)[1] and 5 not in teams_of(s3)[0], str(teams_of(s3)))
    check("`near3` has no such rule: a robot that said it is on a beacon stays on it", teams_of(allocate(stuck, B599, True, "near3"))[0] == [2, 3, 5])

    print("allocation: near3, the simple baseline")
    n1 = allocate(LINE, [A], False, "near3")
    check("one beacon: the three nearest dig, three search; the nearest leads", teams_of(n1) == {0: [0, 1, 2], None: [3, 4, 5]} and lead_of(n1, 0) == 1, str(teams_of(n1)))
    n2 = allocate(LINE, close, False, "near3")
    check("two beacons that want the same robots: the older takes its three nearest, the other gets what is left",
          teams_of(n2) == {0: [1, 2, 3], 1: [0, 4, 5]}, str(teams_of(n2)))  # fmt: skip
    n3 = allocate(moved_free := {**said(n1, LINE), 3: Said(4.5, 7.8), 0: Said(0.2, 5.0, 0)}, [A], False, "near3")
    check("a member still walking is not swapped for a free robot that is nearer", teams_of(n3)[0] == [0, 1, 2] and teams_of(allocate(moved_free, [A], False))[0] == [1, 2, 3])
    n4 = allocate({r: LINE[r] for r in range(5)}, [A, B], True, "near3")
    check("five standing, all beacons known: one dig, and the spare two do not go and wait at the next", teams_of(n4) == {0: [0, 1, 2], None: [3, 4]}, str(teams_of(n4)))
    n5 = allocate(LINE, [A, B, C], True, "near3")
    check("three beacons, six robots: two digs", sorted(len(v) for k, v in teams_of(n5).items() if k is not None) == [3, 3])
    short = {r: v for r, v in said(n1, LINE).items() if r != 1}
    check("a robot lost from the dig: the nearest free robot fills in", teams_of(allocate(short, [A], False, "near3"))[0] == [0, 2, 3])

    print("allocation: ties and agreement")
    tie = {0: Said(2.0, 5.0), 1: Said(6.0, 5.0), 2: Said(4.0, 3.0), 3: Said(4.0, 7.0), 4: Said(4.0, 1.0), 5: Said(4.0, 9.0)}
    a21 = allocate(tie, [(4.0, 5.0)], False)
    check("four robots exactly 2 m away, three places: the lower ids go", teams_of(a21)[0] == [0, 1, 2] and lead_of(a21, 0) == 0, str(teams_of(a21)))
    shuffled = dict(sorted(LINE.items(), key=lambda kv: -kv[0]))
    check("the answer does not depend on the order the table is held in", allocate(shuffled, [A, B], False) == a2)

    rng = random.Random(4)
    fixed = total = one_job = order = same_near3 = 0
    for i in range(300):
        n = rng.choice((3, 4, 5, 6))
        beacons = [(rng.uniform(1, 11), rng.uniform(5, 13)) for _ in range(rng.choice((1, 2, 3)))]
        table = {r: Said(rng.uniform(0, 12), rng.uniform(0, 14), rng.choice((None, None, 0, 1, 2)), rng.random() < 0.3, rng.random() < 0.3) for r in range(n)}
        ice = []
        if i >= 100:  # the last 200 with mapped ice, and with robots that say they cannot get to a beacon
            ice = [(rng.uniform(1, 11), rng.uniform(3, 13), fs.HAZARD_RADIUS) for _ in range(rng.choice((1, 2, 3)))]
            table = {r: Said(v.x, v.y, v.task, v.lead, v.parked and rng.random() < 0.8, frozenset(k for k in range(3) if rng.random() < 0.15)) for r, v in table.items()}
        known = rng.random() < 0.5
        first = allocate(table, beacons, known, hazards=ice)
        again = allocate(said(first, table, parked={r for r in table if table[r].parked}), beacons, known, hazards=ice)
        total += 1
        fixed += again == first
        order += allocate(dict(reversed(list(table.items()))), beacons, known, hazards=tuple(ice)) == first
        sizes = [len(v) for k, v in teams_of(first).items() if k is not None]
        one_job += all(s <= 3 for s in sizes) and sum(s == 3 for s in sizes) <= n // 3 and all(isinstance(lead_of(first, k), int) for k in teams_of(first) if k is not None)
        same_near3 += allocate(table, beacons, known, "near3", hazards=ice) == near3_reference(table, beacons)
    check("300 random tables, 200 of them with mapped ice and blocked robots: announcing the answer and asking again gives the same answer", fixed == total, f"{fixed}/{total}")
    check("...no team over three, no more full teams than robots allow, one lead each", one_job == total, f"{one_job}/{total}")
    check("...the same answer whatever order the table is held in", order == total, f"{order}/{total}")
    check("...and `near3` is the evaluator's baseline, table for table", same_near3 == total, f"{same_near3}/{total}")

    sw = allocate(LINE, [B, A], False, "swarm")
    check("swarm: every robot to the oldest beacon, nearest leads", teams_of(sw) == {0: [0, 1, 2, 3, 4, 5]} and lead_of(sw, 0) == 4, str(teams_of(sw)))
    so = allocate({2: Said(5.0, 6.0)}, [B, A], False, "solo")
    check("solo: a robot alone goes to the first beacon it heard and leads itself", so == {2: (0, True)})


# -- agents -------------------------------------------------------------------


def agents_with(table: dict, beacons: list, n: int = 6, mode: str = "team", shuffle_seed: int = 0) -> list:
    """`n` agents that have each heard the same heartbeats and the same beacon reports, in different orders."""
    out = []
    for r in table:
        a = GameAgent(r, n, 0.0, mode)
        rng = random.Random(shuffle_seed * 100 + r)
        reports = [(x, y, 1.5, 0, 100 + 10 * i, i) for i, (x, y) in enumerate(beacons)]
        reports += [(x + 0.3, y - 0.2, 1.9, 1, 105 + 10 * i, 1) for i, (x, y) in enumerate(beacons)]  # a second, worse report of each
        rng.shuffle(reports)
        for rep in reports:
            a._merge_track(*rep)
        ids = list(table)
        rng.shuffle(ids)
        for q in ids:
            s = table[q]
            a.pubs[q] = {"x": s.x, "y": s.y, "role": "hold" if s.parked else "sweep", "task": None if s.task is None else beacons[s.task], "lead": s.lead, "t": 200}
        out.append(a)
    return out


def test_agents():
    print("agents: filing reports under beacons")
    a = GameAgent(0, 6, 1.0)
    a._merge_track(3.0, 8.0, 1.8, 2, 400, 2)
    a._merge_track(3.4, 8.3, 1.2, 1, 404, 1)
    a._merge_track(8.0, 8.0, 1.9, 4, 390, 4)
    check("two estimates half a metre apart are one beacon, 5 m apart are two", len(a.tracks) == 2)
    k = a._track_near(3.2, 8.1)
    check("the estimate from the shorter range is kept, the age is the earliest", (k.x, k.y, k.by) == (3.4, 8.3, 1) and k.age_key() == (400, 2), str(k.wire()))
    check("oldest first", [t.age_key() for t in a.active()] == [(390, 4), (400, 2)])
    a._merge_track(3.1, 8.05, 0.0, 3, 400, 2, found=True)
    a._merge_track(3.3, 8.2, 0.4, 1, 404, 1)
    check("a pinpointed position is not displaced by a later estimate", (k.x, k.y, k.found) == (3.1, 8.05, True))
    a._merge_track(3.1, 8.05, 0.0, 3, 400, 2, found=True, rescued=True)
    check("rescued beacons leave the active list and stay known", len(a.active()) == 1 and len(a.tracks) == 2)
    d = GameAgent(0, 6, 1.0)
    d._merge_track(6.0, 9.0, 1.95, 1, 500, 1)  # one beacon at (7.1, 9.0), first heard from both sides at the edge of range,
    d._merge_track(8.2, 9.0, 1.97, 4, 501, 4)  # each estimate 1.1 m out: 2.2 m apart, so filed as two
    two = len(d.tracks)
    d._merge_track(7.0, 9.1, 0.9, 1, 500, 1)  # a closer reading moves one of them next to the other
    check("two bad first estimates of one beacon are merged once a better one arrives", two == 2 and len(d.tracks) == 1 and d.tracks[0].age_key() == (500, 1), f"{two} then {len(d.tracks)}")
    orders = set()
    reports = [(3.0, 8.0, 1.8, 2, 400, 2), (3.4, 8.3, 1.2, 1, 404, 1), (2.9, 8.2, 1.5, 5, 398, 5), (8.0, 8.0, 1.9, 4, 390, 4), (7.7, 8.2, 0.7, 3, 395, 3)]
    for perm in itertools.permutations(reports):
        b = GameAgent(0, 6, 1.0)
        for rep in perm:
            b._merge_track(*rep)
        orders.add(tuple(sorted(t.wire() for t in b.tracks)))
    check("reports filed in any of 120 orders give the same beacons", len(orders) == 1, f"{len(orders)} distinct")

    print("agents: hand-built rosters, each robot computing for itself")
    A, B = (3.8, 8.0), (9.6, 9.0)
    for name, table, beacons, expect in (
        ("six in line, one beacon", LINE, [A], {0: [0, 1, 2], None: [3, 4, 5]}),
        ("six in line, two beacons", LINE, [A, B], {0: [0, 1, 2], 1: [3, 4, 5]}),
        ("five standing, two beacons", {r: LINE[r] for r in range(5)}, [A, B], {0: [0, 1, 2], None: [3, 4]}),
        ("four standing, two beacons", {r: LINE[r] for r in (0, 2, 3, 5)}, [A, B], {0: [0, 2, 3], None: [5]}),
        ("three standing, two beacons", {r: LINE[r] for r in (0, 3, 5)}, [A, B], {0: [0, 3, 5]}),
    ):
        team = agents_with(table, beacons)
        views = []
        for ag in team:
            active, alloc = ag.decide(300, (table[ag.id].x, table[ag.id].y, 0.0))
            views.append(ag.team_view)
        agree = all(v == views[0] for v in views)
        got = teams_of({r: (None if k is None else [t.age_key() for t in team[0].active()].index(k), ld) for r, (k, ld) in views[0].items()})
        check(f"{name}: {len(team)} robots agree, and on the right split", agree and got == expect, str(got))

    print("agents: the referee's notice")
    a = GameAgent(2, 6, 5.0)
    a._merge_track(5.0, 8.0, 0.0, 2, 100, 2, found=True)
    a.pubs[2] = {"x": 5.0, "y": 7.0, "role": "hold", "task": (5.0, 8.0), "lead": True, "t": 300}
    for q in (1, 3):
        a.pubs[q] = {"x": 5.0 + (q - 2), "y": 8.0, "role": "hold", "task": (5.0, 8.0), "lead": False, "t": 300}
    _cmd, out = a.step(300, (5.0, 7.8, 1.57), False, [], [], None, notice=False)
    check("on a dig: role hold, task set", a.task is not None and a.role == "hold", a.role)
    _cmd, out = a.step(301, (5.0, 7.8, 1.57), False, [], [], None, notice=True)
    check("told its beacon is out, it says so on the radio", any(m["type"] == "RESCUED" for m in out), str([m["type"] for m in out]))
    _cmd, out = a.step(302, (5.0, 7.8, 1.57), False, [], [], None)
    check("...and goes back to searching by the map", a.task is None and a.pass2 and a.best_signal is None and a.found is None, f"task {a.task} pass2 {a.pass2}")
    b = GameAgent(4, 6, 9.0)
    b.step(302, (9.0, 3.0, 1.57), False, [], [{"type": "RESCUED", "x": 5.0, "y": 8.0, "t0": 100, "first": 2, "from": 2}], None)
    check("a robot that never heard the beacon learns of the rescue from the radio", len(b.tracks) == 1 and b.tracks[0].rescued and b.active() == [])
    c = GameAgent(3, 6, 7.0)
    for q in (2, 4):
        c.pubs[q] = {"x": 7.0 + 2 * (q - 3), "y": 6.0, "role": "sweep", "task": None, "lead": False, "t": 49}
    _cmd, out = c.step(50, (7.0, 6.0, 1.57), False, [(1.6, (7.1, 7.6))], [], None)
    sig = [m for m in out if m["type"] == "SIGNAL"]
    check("hearing a beacon: one SIGNAL, with when and who", len(sig) == 1 and (sig[0]["t0"], sig[0]["first"]) == (50, 3), str(sig))
    check("...acted on a tick later, when the team has it too", c.task is None)
    c.step(51, (7.0, 6.0, 1.57), False, [(1.6, (7.1, 7.6))], [], None)
    check("...then it takes the beacon and leads", c.task is not None and c.lead and c.role == "locate", f"{c.role}")

    print("agents: the map of reported ice that the allocation uses")
    a, b = GameAgent(0, 6, 1.0), GameAgent(1, 6, 3.0)
    _cmd, out = a.step(100, (4.0, 7.0, 1.57), False, [], [], {"x": 4.0, "y": 7.2})  # robot 0's own reflex reports ice
    mine = [m for m in out if m["type"] == "HAZARD"]
    # One alarm maps two discs side by side (fleet_search.HAZARD_SPREAD), so the robot says two HAZARDs.
    check("a robot that meets ice walks by it at once, and says so", len(mine) == 2 and len(a.hazards) == 2)
    check("...but allocates by it a tick later, when the team has it too", a.said_hazards == [])
    other = {"type": "HAZARD", "x": mine[0]["x"] + 0.4, "y": mine[0]["y"], "from": 2}  # robot 2 reports the same patch, 0.4 m off, on the same tick
    a.step(101, (4.0, 7.0, 1.57), False, [], [other], None)
    b.step(101, (6.0, 7.0, 1.57), False, [], [other] + [{**m, "from": 0} for m in mine], None)  # robot 1 hears all three, robot 2's first
    mine_xy = [(m["x"], m["y"]) for m in mine]
    check("two reports of one patch on one tick: both robots file the same ones, whoever heard which first",
          a.said_hazards == b.said_hazards and [h[:2] for h in a.said_hazards] == mine_xy, f"{a.said_hazards} {b.said_hazards}")  # fmt: skip
    relay = {"type": "POSE", "x": 9.0, "y": 9.0, "role": "sweep", "slot": None, "hazards": mine_xy + [(9.0, 11.0)], "from": 3}
    a.step(102, (4.0, 7.0, 1.57), False, [], [relay], None)
    check("ice relayed on a heartbeat is filed too, once", [h[:2] for h in a.said_hazards] == mine_xy + [(9.0, 11.0)], str(a.said_hazards))

    print("agents: whole rounds on point robots, every robot's allocation compared every tick")
    for seed, n, mode, rules in ((500, 6, "team", "classic"), (503, 6, "team", "classic"), (505, 4, "team", "classic"), (501, 6, "swarm", "classic"),
                                 (506, 5, "team", "classic"), (504, 6, "near3", "classic"), (507, 6, "team-resplit", "classic"), (502, 6, "team", "hard"),
                                 (502, 6, "near3", "hard")):  # fmt: skip
        g = Game(seed, mode, n, kinematic=True, rules=rules)
        ticks = disagree = own_wrong = phantom = over_three = maps_differ = early = 0
        while not g.done:
            g.tick()
            if g.t <= 2 * fs.HEARTBEAT:
                continue  # the table is complete once everyone has sent a first heartbeat
            up = [r for r in range(n) if not g.sim.down[r]]
            views = [g.agents[r].team_view for r in up]
            ticks += 1
            disagree += any(v != views[0] for v in views)
            maps_differ += any(g.agents[r].said_hazards != g.agents[up[0]].said_hazards for r in up)
            for r in up:
                a = g.agents[r]
                mine = views[0].get(r, (None, False))
                own_wrong += mine != (None if a.task is None else a.task.age_key(), a.lead)
                phantom += len(a.tracks) > g.nb or any(min(math.hypot(t.x - b[0], t.y - b[1]) for b in g.scenario.beacons) > 1.2 for t in a.tracks)
            if mode != "swarm":
                sizes = {}
                for r in up:
                    if g.agents[r].task is not None:
                        key = g.agents[r].task.age_key()
                        sizes[key] = sizes.get(key, 0) + 1
                over_three += any(v > 3 for v in sizes.values())
        res = g.result()
        name = f"seed {seed}, {n} robots, {mode}" + ("" if rules == "classic" else f", {rules} rules")
        check(f"{name}: all tables agree on all {ticks} ticks", disagree == 0 and res["probe"]["disagree_ticks"] == 0, f"{disagree} ticks differ")
        check(f"  all robots hold the same map of reported ice ({len(g.agents[0].said_hazards)} hazards at the end)", maps_differ == 0, f"{maps_differ} ticks differ")
        check("  each robot does what the others think it does", own_wrong == 0, f"{own_wrong} robot-ticks")
        check("  no beacon invented, none counted twice", phantom == 0, f"{phantom}")
        if mode != "swarm":
            check("  never more than three on one beacon", over_three == 0 and res["probe"]["max_on_one_beacon"] <= 3, f"{over_three} ticks")
        if rules == "hard":
            waits = [round(b - a, 1) for a, b in zip(res["t_heard_s"], res["t_rescued_s"]) if b is not None]
            check("  no victim is out sooner than 25 s after it was first heard", all(w >= 25.0 for w in waits), str(waits))
            pts = round(sum(fg.rescue_points(t, 180.0) for t in res["t_rescues_s"]), 1)
            check(f"  the score is the rescues' worth ({res['score']})", res["score"] == pts and res["robots_lost"] == 0, f"{res['score']} vs {pts}")
        check("  nobody commanded faster than V_SWEEP", res["v_over_limit_ticks"] == 0 and res["v_cmd_max"] <= fs.V_SWEEP + 1e-9, f"max {res['v_cmd_max']}")
        check(f"  the round finishes ({res['rescues']} rescued, {res['round_s']} s, {res['ended']})", res["rescues"] == g.nb or res["ended"] in ("clock", "stalled"))

    # losses: with no reflex a point robot that steps on ice is gone, so these rounds re-plan with 5, 4 and 3 standing
    lost_seen, agree, never_over, finished = set(), True, True, True
    for seed in range(500, 506):
        g = Game(seed, "team", 6, reflex=False, kinematic=True)
        differ = 0
        while not g.done:
            g.tick()
            if g.t <= 2 * fs.HEARTBEAT:
                continue
            up = [r for r in range(6) if not g.sim.down[r]]
            views = [g.agents[r].team_view for r in up]
            differ += any(v != views[0] for v in views)
            sizes = {}
            for r in up:
                if g.agents[r].task is not None:
                    sizes[g.agents[r].task.age_key()] = sizes.get(g.agents[r].task.age_key(), 0) + 1
            never_over &= all(v <= 3 for v in sizes.values())
        res = g.result()
        lost_seen.add(res["robots_lost"])
        agree &= differ <= 2 * res["robots_lost"]  # news of a fall takes a tick to arrive
        finished &= res["rescues"] == 3 if res["robots_lost"] <= 3 else res["ended"] == "fewer than three standing"
    check(f"six rounds with robots lost to ice ({sorted(lost_seen)} lost): tables agree except on the tick a fall is announced", agree)
    check("  never more than three on one beacon", never_over)
    check("  all three rescued whenever three robots are left, and the round is over when they are not", finished)

    print("agents: am I getting to my beacon (the progress check, one agent, hand-fed poses)")

    def walker(hazards=()):
        a = GameAgent(0, 6, 1.0, "team")
        a.task = Track(6.0, 8.0, 0.0, 0, 0, 0, found=True)
        a.role = "converge"
        a.hazards = list(hazards)
        return a

    def feed(a, poses, t0=0, reflex_at=()):
        for i, (x, y) in enumerate(poses):
            t = t0 + i
            a._getting_there(t, (x, y, 0.0), t in reflex_at)
        return [g[0] for g in a.gave_up]

    hz = [(6.0, 5.5, fs.HAZARD_RADIUS)]  # mapped ice between the start and the beacon
    route_pts = fs.plan_path((6.0, 3.0), (6.0, 8.0), fs.keep_out_discs((6.0, 8.0), hz))
    poly = [(6.0, 3.0)] + route_pts
    walk = []
    for (ax, ay), (bx, by) in zip(poly, poly[1:]):
        n = max(1, int(math.hypot(bx - ax, by - ay) / (0.41 / POLICY_HZ)))
        walk += [(ax + (bx - ax) * i / n, ay + (by - ay) * i / n) for i in range(n)]
    a = walker(hz)
    line = [math.hypot(6.0 - x, 8.0 - y) for x, y in walk]
    check(f"a robot walking the planner's way round mapped ice ({len(walk) / POLICY_HZ:.0f} s, straight-line distance growing for "
          f"{sum(b > a2 for a2, b in zip(line, line[1:])) / POLICY_HZ:.0f} s of it) is getting there", feed(a, walk) == [])  # fmt: skip
    a = walker()
    dither = [(6.0 + 0.1 * math.sin(i / 25.0), 3.0) for i in range(int(20 * POLICY_HZ))]
    gave = feed(a, dither)
    check(f"one turning on the spot 5 m out says so after {fg.STUCK_S:.0f} s", len(gave) == 1 and abs(gave[0] - fg.STUCK_S * POLICY_HZ) <= fs.HEARTBEAT, str(gave))
    a = walker()
    first = feed(a, dither[: int(4 * POLICY_HZ)])
    a.hazards.append((1.0, 12.0, fs.HAZARD_RADIUS))  # ice reported far away halfway through: the count goes on
    gave = feed(a, dither[int(4 * POLICY_HZ):], t0=int(4 * POLICY_HZ))
    check("...and a hazard reported elsewhere on the field meanwhile does not restart the count", not first and len(gave) == 1 and abs(gave[0] - fg.STUCK_S * POLICY_HZ) <= fs.HEARTBEAT, str(gave))
    a = walker()
    gave = feed(a, dither, reflex_at=range(int(5 * POLICY_HZ), int(6 * POLICY_HZ)))
    check("a spell in the slip reflex restarts it", len(gave) == 1 and gave[0] >= 14 * POLICY_HZ - fs.HEARTBEAT, str(gave))
    a = walker()
    a.role = "hold"
    check("a robot parked where it means to stand is never flagged", feed(a, dither) == [])
    a = GameAgent(0, 6, 1.0, "near3")
    a.task, a.role = Track(6.0, 8.0, 0.0, 0, 0, 0, found=True), "converge"
    check("near3 does not keep count", feed(a, dither) == [])

    print("agents: a member of a dig team that cannot move")

    def frozen_round(mode: str):
        """Seed 503 on point robots. The first robot that is called to a dig from more than 3 m away has its legs stop
        for the rest of the round: it is told to walk and goes nowhere, as on level 599."""
        g = Game(503, mode, 6, kinematic=True)
        who = t_frozen = beacon = None
        disagree = 0
        while not g.done:
            g.tick()
            up = [r for r in range(6) if not g.sim.down[r]]
            views = [g.agents[r].team_view for r in up]
            disagree += g.t > 2 * fs.HEARTBEAT and any(v != views[0] for v in views)
            if who is None:
                for r in up:
                    a = g.agents[r]
                    if a.task is not None and a.role == "converge" and math.hypot(a.task.x - g.sim.pose(r)[0], a.task.y - g.sim.pose(r)[1]) > 3.0:
                        who, t_frozen, beacon = r, g.t, g._beacon_of(a.task)
                        g.sim.frozen[r] = True
                        break
        return g, who, t_frozen, beacon, disagree

    g, who, t_frozen, beacon, disagree = frozen_round("team")
    res = g.result()
    gave = [e for e in res["gave_up"] if e["robot"] == who]
    check(f"team: robot {who}, frozen at {t_frozen / 50:.1f} s on its way to beacon {beacon}, says it is not getting there",
          bool(gave) and gave[0]["beacon"] == beacon, str(res["gave_up"]))  # fmt: skip
    wait = gave[0]["t_s"] - t_frozen / 50 if gave else math.nan
    check(f"...after {fg.STUCK_S:.0f} s without {fg.PROGRESS_M} m of progress, not sooner, though hazards were reported meanwhile",
          fg.STUCK_S - fs.HEARTBEAT / POLICY_HZ - 0.05 <= wait <= fg.STUCK_S + 2 * fs.HEARTBEAT / POLICY_HZ, f"{wait:.2f} s")  # fmt: skip  (heartbeat sampling, times rounded to 0.1 s)
    later = [e for e in gave[1:] if e["beacon"] == beacon]
    check("...gives that beacon up once (it is not offered back), and any other beacon it is sent to later it gives up the same way",
          not later and all(e["t_s"] > gave[0]["t_s"] for e in gave[1:]), str(gave))  # fmt: skip
    check("...is replaced, and the victim is dug out by three others", res["t_rescued_s"][beacon] is not None and who not in res["rescued_by"][beacon], str(res["rescued_by"]))
    check("...all three victims are out", res["rescues"] == 3, f"{res['rescues']} at {res['t_rescues_s']}")
    check("...every robot computed the same allocation on every tick, the tick it changed included", disagree == 0, f"{disagree} ticks differ")
    # The probe also counts spare robots: with one beacon left, robots outside the dig team carry it as their task.
    # What matters is that no robot of the team that dug a victim out was stuck on the way to it.
    stuck_diggers = [e for e in res["probe"]["stuck"] if e["robot"] in (res["rescued_by"][e["beacon"]] or ())]
    check("...and no dig waited more than 10 s for a robot that was not coming", not stuck_diggers, str(res["probe"]["stuck"]))
    g3, who3, t3, beacon3, _ = frozen_round("near3")
    res3 = g3.result()
    check(f"near3, the same round (robot {who3} frozen at {t3 / 50:.1f} s): it keeps its place and that victim stays buried",
          res3["t_rescued_s"][beacon3] is None and res3["ended"] == "clock" and res3["probe"]["stuck_episodes"] >= 1,
          f"{res3['rescues']} rescued, ended {res3['ended']}, stuck {[(e['robot'], e['stuck_s']) for e in res3['probe']['stuck']]}")  # fmt: skip

    print("agents: the radio option")
    clean = Game(500, "team", kinematic=True)
    short = Game(500, "team", kinematic=True, radio_range=5.0)
    check("no option: the plain bus; a range: the radio study's bus with that range", type(clean.bus) is fs.Bus and type(short.bus).__name__ == "LossyBus" and short.bus.range_m == 5.0)
    while not short.done:
        short.tick()
    res = short.result()
    check("a round on a 5 m radio is played to the end, and the robots do disagree on who digs", res["ended"] in ("all rescued", "clock", "stalled") and res["probe"]["disagree_share"] > 0.05,
          f"{res['rescues']} rescued, disagree on {100 * res['probe']['disagree_share']:.0f} % of ticks, up to {res['probe']['max_on_one_beacon']} on one beacon")  # fmt: skip
    check("...and the result says which radio it was", res["radio_range"] == 5.0 and clean.result()["radio_range"] is None)
    lossy = Game(500, "team", kinematic=True, radio_loss=0.5)
    check("loss alone also takes the lossy bus; solo has no radio whatever is asked", lossy.bus.loss == 0.5 and type(Game(500, "solo", kinematic=True, radio_range=5.0).bus) is fs.Bus)

    r1 = fg.run(504, "team", kinematic=True)
    r2 = fg.run(504, "team", kinematic=True)
    for r in (r1, r2):
        r.pop("wall_s")
    check("the same seed twice gives the same round, event for event", r1 == r2)
    solo = fg.run(504, "solo", kinematic=True)
    check("solo sends nothing on the radio", solo["messages"] == 0)


def main() -> int:
    test_scoring()
    test_level()
    test_transceiver()
    test_paths()
    test_allocation()
    test_agents()
    bad = RESULTS.count(False)
    print(f"\n{len(RESULTS) - bad} of {len(RESULTS)} checks passed" + ("" if not bad else f"  ({bad} FAILED)"))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())

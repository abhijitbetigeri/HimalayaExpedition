"""Snowfield Rescue: a scored game for a team of G1 agents. Three buried, one clock.

    npy newton_track/fleet_game.py --seeds 20 --seed-start 540          # league: team, near3, swarm, solo on the same levels
    npy newton_track/fleet_game.py --seeds 5 --seed-start 500 --mode team --robots 4
    npy newton_track/fleet_game.py --rules hard --mode team --radio-range 5   # the hard rules, on a radio that reaches 5 m
    npy newton_track/fleet_game.py --film 503 --out demo/game_503.mp4   # one round, needs a display
    npy newton_track/fleet_game.py --table results/a.json results/b.json   # league table and paired tests from result files
    npy newton_track/test_fleet_game.py                                 # the rules, no physics, seconds

The game. One level is one seed: the 12 x 14 m snowfield of `fleet_search.py`
with its three hidden ice patches, and THREE buried beacons instead of one (at
least 4 m apart, none within 1.6 m of ice). Six robots by default, 180 simulated
seconds. A victim is rescued when three robots stand and hold within 1.7 m of
the beacon for five seconds running (the dig). Three is fixed: two digs can run
at once only while six robots stand, and with fewer than three standing the
round is over. A robot that falls is out.

    score = 100 per rescue
          + 1 per whole second left on the clock, if all three are rescued
          - 30 per robot lost

Those are the rules `classic` (the default). `--rules hard` changes three
things and nothing else (`RULES`):

    four victims, not three (still at least 4 m apart)
    a dig takes 25 s, not 5
    score = for each rescue, 100 at t = 0 falling in a straight line to 0 at
            the clock (survival falls with burial time), no finishing bonus
          - 30 per robot lost

The field, the team, the 180 s clock and the referee are those of `classic`.
Why each change, from point-robot rounds on levels 500-519 (team, near3,
swarm on a clean radio and team on a 5 m radio, every level played by all
four; `tools/explore_rules2.py`, `out/dev_explore2_report.json`): what a 5 m
radio costs `team`, mean points over 19-20 levels, decaying score:

    dig  5 s, 3 victims   +4.8  (worse on 14 of 20 levels, sign p = 0.12)
    dig 25 s, 3 victims   +6.0  (13 of 20, p = 0.26)
    dig  5 s, 4 victims   +7.9  (15 of 19, p = 0.02)
    dig 25 s, 4 victims  +17.3  (16 of 19, p = 0.004); classic score on the
                                 same rounds +10.3 (p = 0.06)

Neither change alone makes disagreement cost much; together they do. With
three victims and six robots the third beacon is usually heard after a dig
has freed its team, so a pile-up costs a few seconds; with four, two digs run
at once more often and six robots on one beacon leave another unattended for
the whole dig. The decaying score is needed because the classic one counts
only the last rescue's second: rescored that way, the evaluator's physics
rounds on a 5 m radio (dig 5, three victims, levels 700-719) still show no
cost (+1.7 points, p = 0.5, fall term left out), so the score change alone is
not enough either. The clock is not changed: on these rules the swarm already
misses it (4 of 19 levels with a victim left buried), `team` and `near3` do
not.

What the referee calls a dig (`Game._referee`), under either set of rules:
three robots that have EACH, for the whole dig time without a break, stood
within 1.7 m of the true beacon with that beacon as their task, holding still:
their own controller says "hold", their legs are commanded no faster than the
station-keeping crawl (HOLD_CMD), and they have moved no more than HOLD_STEP in
the last half second. That makes them the same three from start to finish. If
more than three qualify, the three that have held longest are the diggers, and
only those three are told the beacon is out. HOLD_STEP is 0.15 m: a parked G1
under station keeping moved at most 0.12 m in half a second (base file, levels
500-503, 17,166 robot-ticks a second or more after parking, 23 of them over
0.10 m); walking at the sweep pace is 0.21 m. `hold_breaks` in a round's
result counts the holds that ended for no other reason than this line.

Who knows what. The referee (`Game`) knows where the beacons and the ice are.
An agent (`GameAgent`) knows: its own pose; what its own transceiver reads,
which is a range and a bearing to every beacon within 2 m that is still
switched on, with no name attached; its own slip reflex; its radio inbox; and
the rules, including that there are three victims. The referee tells the
robots that dug, and only them, one thing: "the beacon you are standing on has
gone silent, it is out". They tell the others over the radio (RESCUED).
Everything else an agent has it sensed or heard. A beacon has no identity for
the agents beyond where it is: two position estimates within ASSOC of each
other are the same burial (`Track`).

Each robot is its own agent, as in `fleet_search.py`, and `GameAgent` is a
subclass of its `RobotAgent`: lanes, pacing, the planner, dig positions, the
slip reflex, the map of searched ground and the second pass are that code,
unchanged. What is new is the question a single beacon never asked: with
several beacons and a dig that takes exactly three, WHO goes WHERE.

The allocation rule (`allocate`, mode `team`). Every robot evaluates the same
pure function on the same table and reads off its own row, so the team agrees
without a leader. The table is what has been said on the radio: each robot's
last heartbeat (where it is, what it is doing, which beacon it says it is on),
and the beacons heard so far, oldest first.

  1. Capacity. floor(standing / 3) digs can be staffed at once: 2, 1 or 0.
  2. Which beacons. Those with the most robots already on them, then the
     oldest. Work in progress is never dropped for a newer signal.
  3. Who. A dig starts when its THIRD robot arrives, so a team is as far from
     its beacon as its farthest member. Among all ways of giving each chosen
     beacon three robots (twenty at most), take the one that makes the sum
     of those distances smallest. With one beacon that is its three nearest
     robots. With two it is not always "the older beacon takes its three
     nearest": that can leave the other dig waiting for a robot from across
     the field.
     Distance is what the robot would have to WALK: the length of the
     planner's own route (`path_len`: `plan_path` round `keep_out_discs`)
     round the ice that has been reported on the radio. A robot with mapped
     ice between it and the beacon counts as far away as it is.
     A robot on its way that has not come half a metre nearer in 8 s says so
     (`_getting_there`; the flag rides on its heartbeat). It then counts 30 m
     further from that beacon for the rest of the round: a free robot takes
     its place, and it is still used when nobody else is standing.
  4. Stick. The split the robots have announced is kept unless the best one
     is more than SWAP shorter, and a robot parked on its beacon is never
     moved. So the teams do not flip as robots walk, and they do change when
     a robot released by one dig is much closer to the next than one called
     from far away.
  5. Everyone else searches, because a robot that cannot dig can still find.
     Only when all three beacons are known is there nothing left to find:
     spare robots then go and wait at a beacon that has no full team yet (it
     will need one or two fewer when a dig team comes free), and failing
     that stand still, since walking over unknown ground only risks ice.
  6. One of the team walks onto the beacon to pinpoint it (the lead): whoever
     says it is doing so, else the nearest.

`near3` is the simple rule `team` has to beat to show that any of the above
matters: the same capacity and the same order of beacons, a robot that has
said it is on a beacon stays on it, and a beacon is filled up to three with
the nearest free robots in a straight line. No search over splits, no
re-deal, no route, no replacing, no waiting at the next beacon. It is the
independent evaluator's baseline, rule for rule. `swarm` is the baseline with
no allocation at all: the radio is on and the search is the same, but every
robot goes to the oldest beacon it has heard of, and when that is rescued
they all move on. `solo` is the floor: radio off, each robot sweeps its own
lane and stands on the first beacon it hears. `team-resplit` is `team` with
one thing changed (see "Lanes" below).

Driving the single-beacon agent for several beacons. `RobotAgent.step()` is
written for one beacon: it has one `best_signal` and one `found`. `GameAgent`
keeps the list of beacons itself (`tracks`) and, each tick, before calling the
parent's `step`, sets those two fields to the beacon this robot is assigned
to, or to None if it is assigned to search, and hands down only the reading
of that beacon, and only if this robot is the lead. The parent then does what
it always did for "the" beacon. When the assignment changes the dig state is
reset (`_switch`), and a robot released to search enters the parent's second
pass, which sends it to the nearest ground its map says nobody has been in
range of. SIGNAL and FOUND are taken out of the inbox before the parent sees
them and are filed under the right beacon.

Lanes. When robots leave the sweep line for a dig, `RobotAgent` would re-split
the field among the sweepers that are left, as it does when a robot falls.
Three robots on 12 m are 4 m apart, twice the transceiver range, and get
there by walking diagonally across each other's ground. In the game the line
keeps its shape instead: a robot that has left for a dig keeps its lane in
the split (the parent already does this for robots that have finished, via
`lane_end`), the sweepers walk on in their own lanes, and the dig team comes
back for its own ground after the dig, sent there by the map of searched
ground. `team-resplit` turns that off, to measure it.

Agreement. The table every robot allocates from holds only what was sent on
earlier ticks, the robot's own entry included (`_pubs`: it uses what its
teammates have heard from it, not what it knows of itself now). The same goes
for the ice the distances are measured round: `said_hazards` is every hazard
that has been said on the radio, a robot's own included one tick after it
said it, filed in the same order by every robot. (The robot walks by its own
map, `hazards`, which has its own finds at once.) So on a clean radio all
standing robots hold the same table and the same map at every tick and
compute the same allocation; `test_fleet_game.py` checks this tick by tick.

The radio. `--radio-range M` and `--radio-loss P` swap in the radio study's
bus (`fleet_comms.LossyBus`): a message reaches only robots within M metres
of its sender, and each receiver misses it with probability P. The robots
then hold different tables, and `RoundProbe` counts the ticks on which they
disagree on who is on which beacon.

What a seed fixes: the ice (the same as `fleet_search.py` for that seed), the
beacons (the first is that file's beacon), transceiver noise, starting joint
noise. Physics is the deterministic CPU engine.

`--kinematic` replaces the physics with point robots that go where they are
told (and a stand-in reflex that backs them off ice). It is for developing
and testing the rules, a hundred times faster. Nothing it prints is a result.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import functools
import itertools
import json
import math
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fleet_search as fs  # noqa: E402
from fleet_search import (  # noqa: E402
    ASSEMBLED_WITHIN, FIELD, HAZARD_RADIUS, HEARTBEAT, POLICY_HZ, ROSTER_AFTER, SENSE_RANGE, TEAM_SIZE, Bus, RobotAgent,
    keep_out_discs, plan_path,
)  # fmt: skip
from fleet_sim import ICE_MU, SNOW_MU, IcePatch, Overlay  # noqa: E402

# -- the rules of the game --------------------------------------------------
N_BEACONS = 3
BEACON_APART = 4.0  # m between any two burials
BEACON_ICE_MARGIN = 1.6  # m from any ice patch, as for the single beacon
N_ROBOTS = 6
CLOCK_S = 180.0
DIG_S = 5.0  # three robots holding at the beacon for this long is a rescue
PTS_RESCUE, PTS_SECOND, PTS_LOST = 100, 1, -30
# What the referee means by "holding": the robot's own controller says so (role "hold"), it is commanded no
# faster than the station-keeping crawl, and it has not moved further than HOLD_STEP in the last half second.
HOLD_CMD = 0.2  # m/s: the cap in `RobotAgent._keep_station`, which is the only thing a parked robot is commanded by
HOLD_WINDOW = POLICY_HZ // 2  # ticks
HOLD_STEP = 0.15  # m in HOLD_WINDOW. See the module docstring for the measurement behind it


@dataclasses.dataclass(frozen=True)
class Rules:
    """One version of the game. `classic` is the game as it was scored before; `hard` is in the module docstring."""

    name: str
    n_beacons: int = N_BEACONS
    clock_s: float = CLOCK_S
    dig_s: float = DIG_S
    decay: bool = False  # a rescue is worth PTS_RESCUE at t = 0 falling in a straight line to 0 at the clock, and there is no finishing bonus


RULES = {
    "classic": Rules("classic"),
    "hard": Rules("hard", n_beacons=4, dig_s=25.0, decay=True),
}


def rescue_points(t_s: float, clock_s: float) -> float:
    """Hard rules: what a rescue at `t_s` is worth. Survival falls with burial time."""
    return round(PTS_RESCUE * max(0.0, 1.0 - t_s / clock_s), 1)

# -- the agents' bookkeeping --------------------------------------------------
# Two position estimates closer than this are the same beacon. An estimate
# taken at the edge of range is off by about 0.35 m (one sigma) and burials are
# 4 m apart, so 2 m splits the difference with about five sigma on either side.
ASSOC = 2.0
SWAP = 1.0  # m: the announced split of robots over digs is kept unless another would start the digs this much sooner (summed walk)
STUCK_S = 8.0  # a robot on its way to a dig that has not come PROGRESS_M nearer (by the path) in this long says so, and is replaced
PROGRESS_M = 0.5
BLOCKED_M = 30.0  # what "I cannot get to that beacon" adds to that robot's distance to it: more than any walk on the field
NO_WAY_M = 30.0  # ...and what a start with no path round the mapped ice adds
STALL_S = 5.0  # every standing robot parked, no dig running, for this long: nothing will change, stop simulating

MODES = {
    "team": {"radio": True, "rule": "team", "hold_lanes": True},
    "near3": {"radio": True, "rule": "near3", "hold_lanes": True},
    "swarm": {"radio": True, "rule": "swarm", "hold_lanes": True},
    "solo": {"radio": False, "rule": "solo", "hold_lanes": True},
    "team-resplit": {"radio": True, "rule": "team", "hold_lanes": False},
}
LEAGUE = ("team", "near3", "swarm", "solo")


# -- the level --------------------------------------------------------------


@dataclasses.dataclass
class GameScenario:
    beacons: list
    patches: list
    starts: list

    @staticmethod
    def sample(seed: int, n_robots: int = N_ROBOTS, n_beacons: int = N_BEACONS, n_patches: int = 3) -> "GameScenario":
        """The level for a seed. Ice and the first beacon are draw for draw what
        `fleet_search.Scenario.sample` gives for the same seed (checked in
        `test_fleet_game.py`), so a level is the ordinary mission's field with
        more victims in it. Further beacons follow the first one's rules (on
        the field, 1 m in from the sides, 5 m up from the start line, 1 m short
        of the far end, at least 1.6 m from ice) plus BEACON_APART from every
        earlier one."""
        rng = np.random.default_rng(1000 + seed)
        x0, x1, y0, y1 = FIELD
        patches = []
        for _ in range(200):
            if len(patches) == n_patches:
                break
            hx, hy = rng.uniform(0.6, 1.0), rng.uniform(0.6, 1.0)
            p = IcePatch(float(rng.uniform(x0 + hx, x1 - hx)), float(rng.uniform(y0 + 2.5, y1 - 1.5)), float(hx), float(hy))
            if all(abs(p.x - q.x) > p.hx + q.hx + 0.8 or abs(p.y - q.y) > p.hy + q.hy + 0.8 for q in patches):
                patches.append(p)

        def draw():
            return (float(rng.uniform(x0 + 1.0, x1 - 1.0)), float(rng.uniform(y0 + 5.0, y1 - 1.0)))

        def off_ice(b):
            return not any(p.contains(*b, margin=BEACON_ICE_MARGIN) for p in patches)

        for _ in range(500):  # the first beacon: the same loop as Scenario.sample
            b = draw()
            if off_ice(b):
                break
        first = b
        for _attempt in range(20):
            # Beacons 2..n, drawn in turn. If the earlier ones leave no room for the last (it happens with four
            # victims, level 515), those after the first are drawn again from where the stream has got to. A level
            # that never needed this, every three-victim level so far, is draw for draw what it was.
            beacons = [first]
            while len(beacons) < n_beacons:
                for _ in range(5000):
                    b = draw()
                    if off_ice(b) and all(math.hypot(b[0] - c[0], b[1] - c[1]) >= BEACON_APART for c in beacons):
                        beacons.append(b)
                        break
                else:
                    break
            if len(beacons) == n_beacons:
                break
        else:
            raise RuntimeError(f"seed {seed}: no room for {n_beacons} beacons")
        lane = (x1 - x0) / n_robots
        starts = [(x0 + (k + 0.5) * lane, y0 - 1.0, math.pi / 2) for k in range(n_robots)]
        return GameScenario(beacons, patches, starts)


class MultiTransceiver:
    """Range and bearing to every beacon within SENSE_RANGE that is still on.

    The noise model is `fleet_search.Transceiver`'s, per beacon: both errors
    grow with distance, 10 % of range and 0.15 rad at the edge. Two numbers are
    drawn per beacon on every call, heard or not, on or off, so the stream
    does not depend on who is in range or on what has been rescued; with one
    beacon it is that class draw for draw.

    `read` is what a robot gets: (range, (x, y) estimate) pairs, nearest first,
    with nothing to say which burial each one is. `read_tagged` is the
    referee's view of the same call, for the log.
    """

    def __init__(self, beacons, seed: int):
        self.beacons = [tuple(b) for b in beacons]
        self.rng = np.random.default_rng(5000 + seed)

    def read_tagged(self, x: float, y: float, off=()) -> list:
        noise = self.rng.normal(size=(len(self.beacons), 2))
        out = []
        for k, (bx, by) in enumerate(self.beacons):
            if k in off:
                continue  # rescued: switched off
            dx, dy = bx - x, by - y
            d = math.hypot(dx, dy)
            if d > SENSE_RANGE:
                continue
            frac = d / SENSE_RANGE
            rng_meas = max(0.05, d * (1.0 + 0.10 * frac * noise[k, 0]))
            brg = math.atan2(dy, dx) + 0.15 * frac * noise[k, 1]
            out.append((rng_meas, (x + rng_meas * math.cos(brg), y + rng_meas * math.sin(brg)), k))
        out.sort(key=lambda e: e[0])
        return out

    def read(self, x: float, y: float, off=()) -> list:
        return [(r, est) for r, est, _k in self.read_tagged(x, y, off)]


# -- the allocation rule ------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Said:
    """One row of the table: what a standing robot has told the team."""

    x: float
    y: float
    task: int | None = None  # the beacon it says it is on, as an index into the list of beacons; None: searching
    lead: bool = False  # it says it is the one pinpointing that beacon
    parked: bool = False  # it is holding position
    blocked: frozenset = frozenset()  # beacons (indices) it says it could not get to


def _splits(ids: list, beacons: list):
    """Every way to give each beacon in `beacons` three of the robots `ids`: dicts beacon -> tuple of ids."""
    if not beacons:
        yield {}
        return
    k, rest = beacons[0], beacons[1:]
    for team in itertools.combinations(ids, TEAM_SIZE):
        left = [r for r in ids if r not in team]
        for more in _splits(left, rest):
            yield {k: team, **more}


def _walk(start, goal, hazards) -> float:
    discs = keep_out_discs(goal, hazards)
    path = plan_path(start, goal, discs)
    if path is None:
        return math.hypot(goal[0] - start[0], goal[1] - start[1]) + NO_WAY_M
    d, at = 0.0, start
    for p in path:
        d += math.hypot(p[0] - at[0], p[1] - at[1])
        at = p
    return d


@functools.lru_cache(maxsize=1 << 15)
def _walk_cached(sx: float, sy: float, gx: float, gy: float, hazards: tuple) -> float:
    return _walk((sx, sy), (gx, gy), hazards)


def path_len(start, goal, hazards=(), cached: bool = True) -> float:
    """Metres to walk from `start` to `goal` round the mapped ice in `hazards` ((x, y, r) discs).

    It is the length of the route `RobotAgent` itself would plan: `fleet_search.plan_path` round
    `keep_out_discs`, the same two calls `route()` makes, so a hazard zone that holds the goal shrinks as
    it does there and a start inside a zone may leave it. With nothing mapped, or nothing in the way,
    it is the straight line. If the planner finds no way it is the straight line plus NO_WAY_M, which
    ranks such a robot behind every robot that has a way and still orders the ones that have none.

    A pure function, and the cache does not change that: the six robots ask the same questions on
    the same tick, and one answer serves them all.
    """
    if not hazards:
        return math.hypot(goal[0] - start[0], goal[1] - start[1])
    if cached:
        return _walk_cached(float(start[0]), float(start[1]), float(goal[0]), float(goal[1]), tuple(hazards))
    return _walk((float(start[0]), float(start[1])), (float(goal[0]), float(goal[1])), tuple(hazards))


def allocate(robots: dict, beacons: list, all_known: bool, rule: str = "team", swap: float = SWAP, hazards=()) -> dict:
    """Who goes where. A pure function of the shared table, so every robot gets the same answer.

    robots     id -> Said, the standing robots
    beacons    (x, y) of every beacon known and not yet rescued, oldest first
    all_known  every victim in the game has been heard (rescued or not)
    returns    id -> (index of its beacon, or None for "search"; is it the lead)

    Rule `team`, in the order it is applied:

      capacity   floor(standing / 3) digs can be staffed at once.
      which      the beacons with the most robots already saying they are on
                 them, then the oldest. Work in progress is not dropped for a
                 newer signal.
      who        a dig starts when its THIRD robot arrives, so a team is as
                 far away as its farthest member. Of all ways to give each
                 chosen beacon three robots, the best is the one with the
                 smallest sum of those distances over the digs. A robot that
                 is parked on its beacon stays there. The split the robots
                 have already announced is kept unless the best one is more
                 than `swap` metres shorter: without that the teams would
                 change every time two robots drew level.
      the rest   search. If every victim is known there is nothing to find,
                 and they go and wait at a beacon that has no full team yet.
      lead       whoever says it is pinpointing the beacon (lower id if two
                 do), else the nearest of the team.

    Ties are broken by robot id and by beacon age, never by anything a robot
    knows privately.

    Distance, for `team`, is what the robot would have to walk (`path_len`
    round `hazards`, the ice that has been reported on the radio), plus
    BLOCKED_M if the robot has said it could not get to that beacon. So a robot
    with mapped ice between it and the beacon counts as far away as it is, and
    one that is not getting there is the last to be picked: a free robot takes
    its place, and it is still used if there is nobody else.

    Rule `near3` is the simple baseline: the same capacity and the same order of
    beacons; a robot that has said it is on a beacon stays on it; the beacon
    is filled up to three with the nearest free robots, in a straight line.
    No search over splits, no re-deal, no path, no replacing, no waiting at
    the next beacon. `swarm` and `solo` send every robot to the oldest beacon.
    """
    ids = sorted(robots)
    nb = len(beacons)
    hazards = tuple(hazards)
    memo = {}

    def line(r, k):
        return math.hypot(robots[r].x - beacons[k][0], robots[r].y - beacons[k][1])

    def dist(r, k):
        if rule != "team":
            return line(r, k)
        if (r, k) not in memo:
            memo[r, k] = path_len((robots[r].x, robots[r].y), beacons[k], hazards) + (BLOCKED_M if k in robots[r].blocked else 0.0)
        return memo[r, k]

    def near(k):
        return lambda r: (dist(r, k), r)

    teams = {k: [] for k in range(nb)}
    if rule in ("swarm", "solo"):
        if nb:
            teams[0] = list(ids)  # everyone to the oldest beacon
    elif rule == "near3":
        saying = {k: [r for r in ids if robots[r].task == k] for k in range(nb)}
        rank = sorted(range(nb), key=lambda k: (-min(len(saying[k]), TEAM_SIZE), k))
        taken = set()
        for k in rank[: len(ids) // TEAM_SIZE]:
            team = sorted((r for r in saying[k] if r not in taken), key=near(k))[:TEAM_SIZE]
            team += sorted((r for r in ids if r not in taken and r not in team and robots[r].task is None), key=near(k))[: TEAM_SIZE - len(team)]
            if len(team) < TEAM_SIZE:  # only robots that say they are on another beacon are left
                team += sorted((r for r in ids if r not in taken and r not in team), key=near(k))[: TEAM_SIZE - len(team)]
            teams[k] = team
            taken.update(team)
    elif rule == "team":
        saying = {k: [r for r in ids if robots[r].task == k] for k in range(nb)}
        capacity = len(ids) // TEAM_SIZE
        rank = sorted(range(nb), key=lambda k: (-min(len(saying[k]), TEAM_SIZE), k))
        chosen, waiting = rank[:capacity], rank[capacity:]
        parked = {k: [r for r in saying[k] if robots[r].parked] for k in chosen}
        if any(len(v) > TEAM_SIZE for v in parked.values()):
            parked = {k: [] for k in chosen}  # more than three parked on one beacon: nothing to hold on to
        best = kept = None
        for split in _splits(ids, chosen):
            if any(r not in split[k] for k in chosen for r in parked[k]):
                continue
            far = [max(dist(r, k) for r in split[k]) for k in chosen]
            cost = (sum(far), max(far, default=0.0), sum(dist(r, k) for k in chosen for r in split[k]), tuple(split[k] for k in chosen))
            if best is None or cost < best[0]:
                best = (cost, split)
            if all(r in split[k] for k in chosen for r in saying[k]) and (kept is None or cost < kept[0]):
                kept = (cost, split)
        if best is not None:
            pick = kept if kept is not None and kept[0][0] - best[0][0] <= swap else best
            for k in chosen:
                teams[k] = list(pick[1][k])
        if all_known:
            free = [r for r in ids if not any(r in m for m in teams.values())]
            for k in waiting:  # nothing left to find: wait where the next dig will be
                while len(teams[k]) < TEAM_SIZE and free:
                    r = min(free, key=near(k))
                    teams[k].append(r)
                    free.remove(r)
    else:
        raise ValueError(rule)

    out = {r: (None, False) for r in ids}
    for k, members in teams.items():
        if not members:
            continue
        leading = [r for r in members if robots[r].lead and robots[r].task == k]
        lead = min(leading) if leading else min(members, key=near(k))
        for r in members:
            out[r] = (k, r == lead)
    return out


# -- the agent ----------------------------------------------------------------


class Track:
    """One burial as an agent knows it: where, how well, since when, and whether it is done."""

    __slots__ = ("x", "y", "rng", "by", "t0", "first", "found", "rescued")

    def __init__(self, x, y, rng, by, t0, first, found=False, rescued=False):
        self.x, self.y, self.rng, self.by = float(x), float(y), float(rng), int(by)
        self.t0, self.first = int(t0), int(first)  # the tick it was first heard and by whom: its age, the same for everyone
        self.found, self.rescued = bool(found), bool(rescued)

    def age_key(self):
        return (self.t0, self.first)

    def wire(self):
        return (self.x, self.y, self.rng, self.by, self.t0, self.first, self.found, self.rescued)


class GameAgent(RobotAgent):
    """`RobotAgent` playing Snowfield Rescue. See the module docstring.

    Added to the parent's radio vocabulary:

      SIGNAL    now also says when the beacon was first heard, and by whom
      RESCUED   the beacon here is out (sent by the robots that dug it)
      TASK      which beacon I am on now, and whether I am pinpointing it; sent
                when that changes, so nobody waits for my next heartbeat
      POSE      the heartbeat also carries my task and every beacon I know of,
                so a robot that missed a one-shot message catches up; a robot
                still sweeping also gives the far end of its lane as its claim,
                which keeps second-pass robots off ground the line is about
                to cover

    Overridden from the parent, each a few lines: `_news` (beacons travel as
    tracks, not as the parent's single `sig`/`found`), `_watch` (a teammate
    that left the line for a dig is not waited for and keeps its lane),
    `_dig_slot`/`_heard` (a dig position claimed round another beacon does
    not block one round mine), `_go` (a sweeper walks round a dig site in its
    lane; a lead still out of earshot of its beacon walks at sweep pace).
    """

    def __init__(self, rid: int, n: int, start_x: float, mode: str = "team", n_beacons: int = N_BEACONS):
        cfg = MODES[mode]
        super().__init__(rid, n, start_x, coordinated=cfg["radio"])
        self.mode, self.rule, self.hold_lanes = mode, cfg["rule"], cfg["hold_lanes"]
        self.n_beacons = n_beacons  # a rule of the game, known to every player
        self.tracks: list[Track] = []
        self.task: Track | None = None  # the beacon I am assigned to
        self.lead = False  # ...and whether I am the one who walks onto it
        self.pubs = {}  # id -> what that robot last said: x, y, role, task (x, y) or None, lead, t. Mine included
        self._sent = None  # (tick, fields) I sent this tick; it joins `pubs` next tick, when my teammates have it too
        self._told = (None, False)  # the task and lead flag in my last TASK or POSE
        self.gone = set()  # robots I have heard are down
        self.team_view = {}  # the whole allocation as I computed it this tick: id -> (beacon age key or None, lead)
        self.standby = None  # where I stand when there is nothing left to find and no dig to join
        self._t = 0
        self._approach = False
        self._ring = False
        self.switches = 0  # times my assignment changed, for the log
        # Mapped ice as the TEAM knows it: every hazard that has been said on the radio, my own included
        # one tick after I said it. `self.hazards` (the parent's) is what I walk by and has mine at once.
        self.said_hazards = []
        self._haz_sent = None  # (tick, [(x, y)]) hazards I reported this tick
        self.blocked = []  # beacons (tracks) I have said I cannot get to
        self._prog = None  # (my beacon, where I stood at my heartbeats over the last STUCK_S)
        self.gave_up = []  # (tick, beacon x, beacon y, my x, my y), for the log

    # ---- beacons ----

    def _track_near(self, x: float, y: float, active_only: bool = False):
        best, best_d = None, ASSOC
        for k in self.tracks:
            if active_only and k.rescued:
                continue
            d = math.hypot(k.x - x, k.y - y)
            if d < best_d:
                best, best_d = k, d
        return best

    def _merge_track(self, x, y, rng, by, t0, first, found=False, rescued=False) -> Track:
        """File a report under the beacon it belongs to. Order of arrival does
        not matter: the age is the earliest, the estimate is the one taken at
        the shortest range (a pinpointed position beats any estimate), and
        rescued stays rescued."""
        k = self._track_near(x, y)
        if k is None:
            k = Track(x, y, rng, by, t0, first, found, rescued)
            self.tracks.append(k)
            return k
        if (t0, first) < k.age_key():
            k.t0, k.first = int(t0), int(first)
        k.rescued = k.rescued or bool(rescued)
        if found and not k.found:
            k.x, k.y, k.rng, k.by, k.found = float(x), float(y), 0.0, int(by), True
            self._settle(k)
        elif not k.found and (rng, by) < (k.rng, k.by):
            k.x, k.y, k.rng, k.by = float(x), float(y), float(rng), int(by)
            self._settle(k)
        return k

    def _settle(self, k: Track):
        """`k` has just moved. If that brings it within ASSOC of another track,
        the two were one beacon all along: two first estimates from the edge
        of range, each a metre out in opposite directions (about one pair in
        a million). Left alone, the second would be a victim nobody can dig
        out, and would make three beacons look like four."""
        for o in [o for o in self.tracks if o is not k and math.hypot(o.x - k.x, o.y - k.y) < ASSOC]:
            if o.age_key() < k.age_key():
                k.t0, k.first = o.t0, o.first
            k.rescued = k.rescued or o.rescued
            if (o.found and not k.found) or (not k.found and (o.rng, o.by) < (k.rng, k.by)):
                k.x, k.y, k.rng, k.by, k.found = o.x, o.y, o.rng, o.by, o.found
            self.tracks.remove(o)
            if self.task is o:
                self.task = k
            self.blocked = [k if b is o else b for b in self.blocked]

    def active(self) -> list:
        """Beacons known and not rescued, oldest first: the order everyone ranks them in."""
        return sorted((k for k in self.tracks if not k.rescued), key=Track.age_key)

    # ---- the shared table and my row in it ----

    def _table(self, t: int, pose, active: list) -> dict:
        def index(task_xy):
            if task_xy is None:
                return None
            best, best_d = None, ASSOC
            for i, k in enumerate(active):
                d = math.hypot(k.x - task_xy[0], k.y - task_xy[1])
                if d < best_d:
                    best, best_d = i, d
            return best

        table = {}
        if not self.coordinated:
            return {self.id: Said(pose[0], pose[1], None if self.task is None or self.task.rescued else active.index(self.task), True, self.holding)}
        for r, p in self.pubs.items():
            if r in self.gone or p["role"] == "down" or (r != self.id and t - p["t"] > ROSTER_AFTER):
                continue
            k = index(p["task"])
            cannot = frozenset(i for i in map(index, p.get("blocked", ())) if i is not None)
            table[r] = Said(p["x"], p["y"], k, bool(p["lead"]) and k is not None, p["role"] == "hold", cannot)
        if self.id not in table:  # before my first heartbeat
            table[self.id] = Said(pose[0], pose[1])
        return table

    def decide(self, t: int, pose):
        """The allocation as this robot computes it: (beacons, oldest first; id -> (index, lead))."""
        active = self.active()
        alloc = allocate(self._table(t, pose, active), [(k.x, k.y) for k in active], len(self.tracks) >= self.n_beacons, self.rule,
                         hazards=self.said_hazards)  # fmt: skip
        self.team_view = {r: (None if k is None else active[k].age_key(), lead) for r, (k, lead) in alloc.items()}
        return active, alloc

    def _switch(self, new):
        """My assignment changed: forget the dig I was on. A robot released to
        search goes into the parent's second pass, which sends it to the
        nearest ground its map says is unsearched."""
        self.switches += 1
        self.slot = None
        self.holding = False
        self.stuck_ticks = 0
        self.said = math.inf
        self.sides.clear()  # a waypoint committed for the old goal is not a way to the new one
        self._prog = None
        if new is None and self.coordinated:
            self.pass2 = True
            self.claim = self.claim_k = None
            self.rest = self.rest_k = None
            self.resting = self.following = False
        self.task = new

    # ---- one tick ----

    def step(self, t: int, pose, down: bool, readings, inbox: list, ice_event=None, notice: bool = False):
        """Returns (command, outbox). `readings` is `MultiTransceiver.read`;
        `notice` is the referee's one message: the beacon you dug is out."""
        self._t = t
        in_reflex = self.role == "backoff"  # the referee's label from the end of the last tick: the slip reflex had my legs
        if self._sent is not None and self._sent[0] < t:
            mine = self.pubs.setdefault(self.id, {"x": pose[0], "y": pose[1], "role": "sweep", "task": None, "lead": False, "t": t})
            mine.update(self._sent[1])
            mine["t"] = t
            self._sent = None
        reports = []  # (sender, order, x, y): hazards said on the radio and due this tick, mine of last tick among them
        if self._haz_sent is not None and self._haz_sent[0] < t:
            reports += [(self.id, i, x, y) for i, (x, y) in enumerate(self._haz_sent[1])]
            self._haz_sent = None

        # -- what came in: beacons and tasks are mine to file, the rest is the parent's --
        rest = []
        for m in inbox:
            src, typ = m["from"], m["type"]
            if typ == "HAZARD":
                reports.append((src, len(reports), m["x"], m["y"]))
            elif typ == "POSE":
                reports += [(src, len(reports) + i, h[0], h[1]) for i, h in enumerate(m.get("hazards", ()))]
            if typ == "SIGNAL":
                self._merge_track(m["x"], m["y"], m["range"], src, m.get("t0", t), m.get("first", src))
            elif typ == "FOUND":
                self._merge_track(m["x"], m["y"], 0.0, src, m.get("t0", t), m.get("first", src), found=True)
            elif typ == "RESCUED":
                self._merge_track(m["x"], m["y"], 0.0, src, m.get("t0", t), m.get("first", src), found=True, rescued=True)
            elif typ == "TASK":
                if src in self.pubs:
                    self.pubs[src].update(task=m["task"], lead=m["lead"], blocked=m.get("blocked", ()))
            else:
                if typ == "POSE":
                    self.pubs[src] = {"x": m["x"], "y": m["y"], "role": m["role"], "task": m.get("task"), "lead": m.get("lead", False),
                                      "blocked": m.get("blocked", ()), "t": t}  # fmt: skip
                    if m["role"] == "down":
                        self.gone.add(src)
                    for b in m.get("beacons", ()):
                        self._merge_track(*b)
                elif typ == "DOWN":
                    self.gone.add(src)
                rest.append(m)
        # The same reports in the same order for every robot (by sender, then as sent), filed by the parent's
        # rule (`_add_hazard`: one within 0.6 m of a hazard already held is that hazard), give the same list.
        for _src, _i, hx, hy in sorted(reports, key=lambda e: e[:2]):
            if all(math.hypot(hx - ox, hy - oy) > 0.6 for ox, oy, _r in self.said_hazards):
                self.said_hazards.append((float(hx), float(hy), HAZARD_RADIUS))

        if down:
            self.task, self.lead, self.standby = None, False, None
            self.best_signal = self.found = None
            return super().step(t, pose, True, None, rest, None)

        # -- who goes where: the same function of the same table for every robot --
        active, alloc = self.decide(t, pose)
        k, lead = alloc[self.id]
        new = None if k is None else active[k]
        if new is not self.task:
            self._switch(new)
        self.lead = lead
        lead_id = self.id if lead else next((r for r, (kk, ld) in alloc.items() if kk == k and ld), self.id)

        # -- my own transceiver, and the referee. Said now, acted on next tick, when everyone has it --
        extra = []
        mine = {}
        for rng_meas, est in readings or ():
            trk = self._track_near(est[0], est[1])
            if trk is None:
                trk = self._merge_track(est[0], est[1], rng_meas, self.id, t, self.id)
                extra.append({"type": "SIGNAL", "x": est[0], "y": est[1], "range": rng_meas, "t0": t, "first": self.id})
            elif trk.rescued:
                continue
            elif not trk.found and rng_meas < trk.rng - 0.05:
                trk.x, trk.y, trk.rng, trk.by = est[0], est[1], rng_meas, self.id
                self._settle(trk)
                extra.append({"type": "SIGNAL", "x": est[0], "y": est[1], "range": rng_meas, "t0": trk.t0, "first": trk.first})
            mine[id(trk)] = (rng_meas, est)
        if notice:
            # Which beacon? The one I am standing at: I was within 1.7 m of it, and no other is within 2.3 m of me.
            near = [k2 for k2 in self.tracks if not k2.rescued and math.hypot(k2.x - pose[0], k2.y - pose[1]) < ASSEMBLED_WITHIN + 1.0]
            if near:
                done = min(near, key=lambda k2: math.hypot(k2.x - pose[0], k2.y - pose[1]))
                done.rescued = True
                extra.append({"type": "RESCUED", "x": done.x, "y": done.y, "t0": done.t0, "first": done.first})

        # -- hand the parent "the" beacon: mine, or none --
        reading = None
        self._approach = False
        if self.task is None:
            self.best_signal = self.found = None
        else:
            trk = self.task
            self.best_signal = (trk.rng, (trk.x, trk.y), lead_id)
            self.found = (trk.x, trk.y) if trk.found else None
            if lead:
                reading = mine.get(id(trk))
                self._approach = reading is None
        idle = self.task is None and self.coordinated and len(self.tracks) >= self.n_beacons
        if not idle:
            self.standby = None
        elif self.standby is None:
            self.standby = (pose[0], pose[1])

        cmd, out = super().step(t, pose, False, reading, rest, ice_event)

        if idle:  # every victim is known and I have no dig to go to: stand, do not wander over unknown ground
            cmd = self._keep_station(pose, self.standby)
            self.role, self.target, self.claim = "hold", None, None
        self._getting_there(t, pose, in_reflex)

        # -- what goes out --
        msgs = []
        said = None
        task_xy = None if self.task is None else (self.task.x, self.task.y)
        cannot = [(k2.x, k2.y) for k2 in self.blocked if not k2.rescued]
        mine_haz = [(m["x"], m["y"]) for m in out if m["type"] == "HAZARD"]
        if mine_haz:
            self._haz_sent = (t, mine_haz)
        for m in out:
            if m["type"] == "SIGNAL":
                continue  # mine are in `extra`, filed by beacon
            if m["type"] == "FOUND" and self.task is not None:
                trk = self.task
                trk.x, trk.y, trk.rng, trk.by, trk.found = float(m["x"]), float(m["y"]), 0.0, self.id, True
                self._settle(trk)
                m.update(t0=trk.t0, first=trk.first)
                task_xy = (trk.x, trk.y)
            elif m["type"] == "POSE":
                m.update(task=task_xy, lead=self.lead, blocked=cannot, beacons=[k2.wire() for k2 in self.tracks])
                if idle:
                    m["claim"] = None
                elif self.role == "sweep" and m.get("claim") is None:
                    m["claim"] = (self._lane_x(t, pose), FIELD[3] - 0.3)
                said = {"x": m["x"], "y": m["y"], "role": m["role"], "task": task_xy, "lead": self.lead, "blocked": cannot}
            msgs.append(m)
        msgs += extra
        now = (None if self.task is None else id(self.task), self.lead, len(cannot))
        if said is None and now != self._told and self.coordinated:
            msgs.append({"type": "TASK", "task": task_xy, "lead": self.lead, "blocked": cannot})
            said = {"task": task_xy, "lead": self.lead, "blocked": cannot}
        if said is not None:
            self._told = now
            self._sent = (t, said)
        return cmd, msgs

    def _getting_there(self, t: int, pose, in_reflex: bool):
        """Am I getting to my beacon? If not, say so, and the allocation will send somebody else.

        A robot on its way to a dig (any role but "hold", further than
        ASSEMBLED_WITHIN from the beacon) notes where it stood at each of its
        heartbeats. If the walk left from where it stood STUCK_S ago is not
        PROGRESS_M longer than the walk left from here, both measured now
        (`path_len` round the ice on its own map, to the beacon as it is known
        now), it adds the beacon to `blocked`. That rides on every heartbeat
        and goes out at once in a TASK; `allocate` then counts the robot
        BLOCKED_M further from that beacon than it is, for every robot alike,
        since the flag is in the shared table. It stays on the list for the
        round: the dig is not offered back to it while anyone else can go.

        Both ends are measured on today's map, so a hazard reported elsewhere
        on the field does not restart the count. A spell in the slip reflex
        does: backing off ice is not a failure to get there. Only `team` uses
        the flag, so only `team` keeps count.

        Level 599 is the case this is for: a helper turned to and fro for 140 s
        in the 10 cm between two keep-out zones, 5 m from the beacon, with
        three idle robots 5 to 6 m away and none of them a metre nearer.
        """
        trk = self.task
        if (self.rule != "team" or trk is None or self.role == "hold" or in_reflex or any(b is trk for b in self.blocked)
                or math.hypot(trk.x - pose[0], trk.y - pose[1]) < ASSEMBLED_WITHIN):  # fmt: skip
            self._prog = None
            return
        if t % HEARTBEAT != self.id % HEARTBEAT:
            return
        if self._prog is None or self._prog[0] is not trk:
            self._prog = (trk, collections.deque())
        seen = self._prog[1]
        seen.append((t, pose[0], pose[1]))
        window = int(STUCK_S * POLICY_HZ)
        while len(seen) > 1 and t - seen[1][0] >= window:
            seen.popleft()
        t0, x0, y0 = seen[0]
        if t - t0 < window:
            return
        goal = (trk.x, trk.y)
        if path_len((x0, y0), goal, self.hazards, cached=False) - path_len((pose[0], pose[1]), goal, self.hazards, cached=False) < PROGRESS_M:
            self.blocked.append(trk)
            self.gave_up.append((t, trk.x, trk.y, pose[0], pose[1]))
            self._prog = None

    # ---- the parent's hooks ----

    def _news(self, t: int) -> dict:
        news = super()._news(t)
        news.pop("sig", None)  # beacons travel as tracks (POSE "beacons"); the parent's single signal would
        news.pop("found", None)  # pull a robot assigned to search off to a dig
        if "cov" not in news and self.cov is not None and t % (fs.COV_EVERY * HEARTBEAT) == self.id % HEARTBEAT:
            news["cov"] = np.packbits(self.cov).tobytes().hex()  # the map is worth sharing whatever I am doing
        return news

    def _watch(self):
        """A teammate that has left the sweep line for a dig, or is searching
        by the map, is not coming back to the line: do not wait for it at the
        far end. With `hold_lanes` it also keeps its lane in the split, at the
        x where it left, exactly as the parent treats a robot that has
        finished its lane."""
        super()._watch()
        for r, p in self.pubs.items():
            if r == self.id or r in self.arrived or r not in self.roster:
                continue
            if p["task"] is not None or p["role"] in ("locate", "converge", "search"):
                self.arrived.add(r)
                if self.hold_lanes:
                    self.lane_end.setdefault(r, self.roster[r]["x"])

    def _same_dig(self, r: int) -> bool:
        p = self.pubs.get(r)
        return p is not None and p["task"] is not None and self.task is not None and self._track_near(*p["task"], active_only=True) is self.task

    def _dig_slot(self, t: int, me, centre):
        self._ring = True
        try:
            return super()._dig_slot(t, me, centre)
        finally:
            self._ring = False

    def _heard(self, t: int) -> dict:
        heard = super()._heard(t)
        if self._ring:  # choosing a dig position: a slot number held round another beacon is not a slot on this ring
            heard = {r: (i if self._same_dig(r) else {**i, "slot": None}) for r, i in heard.items()}
        return heard

    def _go(self, me, goal, v_max: float, stop_within: float, teammates=()):
        if self.role == "locate" and self._approach:
            v_max = max(v_max, fs.V_SWEEP)  # the parent's pinpointing pace is for the last two metres, in earshot of the beacon
        if self.role == "sweep" and not teammates and self.coordinated:
            # a dig team parked in my lane: walk round it (the parent's sweep never met parked robots short of the far end)
            teammates = [(p["x"], p["y"], 0.45) for r, p in self.pubs.items()
                         if r != self.id and r not in self.gone and p["task"] is not None and p["role"] in ("hold", "locate")]  # fmt: skip
        return super()._go(me, goal, v_max, stop_within, teammates)


# -- no-physics stand-ins, for developing and testing the rules ---------------


class KinematicSim:
    """Point robots that go where they are told. `FleetSim`'s interface, none of its physics.

    Forward speed is 0.82 of what is commanded, which is what the walking
    policy makes of 0.5 m/s (FLEET.md: 0.41). A robot on ice falls unless
    `KinematicReflex` is driving it."""

    def __init__(self, starts, patches=(), **_):
        self.n = len(starts)
        self.patches = list(patches)
        self._p = np.array(starts, dtype=float)
        self.down = np.zeros(self.n, dtype=bool)
        self.t = 0
        self.protected = np.zeros(self.n, dtype=bool)
        self.frozen = np.zeros(self.n, dtype=bool)  # for the tests: a robot that is told to walk and does not get anywhere

    def pose(self, r: int):
        return float(self._p[r, 0]), float(self._p[r, 1]), float(self._p[r, 2])

    def on_ice(self, r: int) -> bool:
        return any(p.contains(self._p[r, 0], self._p[r, 1]) for p in self.patches)

    def step(self, commands):
        dt = 1.0 / POLICY_HZ
        for r in range(self.n):
            if self.down[r] or self.frozen[r]:
                continue
            v, vy, wz = (float(c) for c in commands[r])
            v = 0.82 * v if v > 0 else v
            yaw = self._p[r, 2] + wz * dt
            self._p[r] = (self._p[r, 0] + (v * math.cos(yaw) - vy * math.sin(yaw)) * dt, self._p[r, 1] + (v * math.sin(yaw) + vy * math.cos(yaw)) * dt, yaw)
            if self.on_ice(r) and not self.protected[r]:
                self.down[r] = True
        self.t += 1


class KinematicReflex:
    """Stand-in for `IceReflex` on a `KinematicSim`: on ice, stop 0.9 s, back out 0.6 m, settle 0.5 s."""

    def __init__(self, sim: KinematicSim):
        self.sim = sim
        self.active = np.zeros(sim.n, dtype=bool)
        self._t = np.zeros(sim.n, dtype=int)
        self._edge = np.zeros((sim.n, 2))
        self._back = np.zeros((sim.n, 2))
        self._settle = np.zeros(sim.n, dtype=int)
        sim.protected[:] = True

    def filter(self, cmd_in):
        sim = self.sim
        cmd = np.array(cmd_in, dtype=np.float32, copy=True).reshape(sim.n, 3)
        events = []
        for r in range(sim.n):
            if sim.down[r]:
                self.active[r] = False
                continue
            x, y, yaw = sim.pose(r)
            if not self.active[r] and sim.on_ice(r):
                self.active[r] = True
                self._t[r] = self._settle[r] = 0
                self._edge[r] = (x, y)
                self._back[r] = (-math.cos(yaw), -math.sin(yaw))
                events.append({"robot": r, "type": "ice", "x": x, "y": y, "t": int(sim.t)})
            if self.active[r]:
                self._t[r] += 1
                cleared = float((np.array([x, y]) - self._edge[r]) @ self._back[r])
                if self._t[r] <= 45:
                    cmd[r] = 0.0
                elif cleared < 0.6 and not self._settle[r]:
                    cmd[r] = (-0.25, 0.0, 0.0)
                else:
                    cmd[r] = 0.0
                    self._settle[r] += 1
                    if self._settle[r] >= 25:
                        self.active[r] = False
        return cmd, events


# -- the referee --------------------------------------------------------------


@dataclasses.dataclass
class GameOverlay(Overlay):
    """`Overlay` plus the game's three beacons: (x, y, state), state one of buried, heard, found, rescued."""

    beacons: list = dataclasses.field(default_factory=list)


class _Contacts:
    """Which pairs of robots are touching, from the physics engine's own contact list."""

    def __init__(self, sim):
        mm = sim.solver.mj_model
        root = np.asarray(mm.body_rootid)[np.asarray(mm.geom_bodyid)]
        self.robot_of = np.where(root > 0, (root - 1) // sim.bodies_per_robot, -1)
        self.md = sim.solver.mj_data

    def pairs(self) -> set:
        n = int(self.md.ncon)
        if n == 0:
            return set()
        g = np.asarray(self.md.contact.geom[:n])
        a, b = self.robot_of[g[:, 0]], self.robot_of[g[:, 1]]
        m = (a >= 0) & (b >= 0) & (a != b)
        return {(int(min(i, j)), int(max(i, j))) for i, j in zip(a[m], b[m])}


class Game:
    """One round: physics, agents, radio, transceiver, and the referee. `tick()` until `done`.

    Laid out like `fleet_search.Mission`, whose tick this follows step for
    step (agents decide, yaw slew limit, radio with one tick of latency, slip
    reflex, physics, scoring). The referee's rules are in `_referee`.
    """

    def __init__(self, seed: int, mode: str = "team", n_robots: int = N_ROBOTS, clock_s: float | None = None, reflex: bool = True,
                 flush: bool = False, kinematic: bool = False, n_beacons: int | None = None, ice_mu: float = ICE_MU, snow_mu: float = SNOW_MU,
                 rules: str = "classic", radio_range: float | None = None, radio_loss: float = 0.0):  # fmt: skip
        if mode not in MODES:
            raise ValueError(mode)
        self.rules = RULES[rules]
        clock_s = self.rules.clock_s if clock_s is None else clock_s
        n_beacons = self.rules.n_beacons if n_beacons is None else n_beacons
        self.seed, self.mode, self.n, self.clock_s = seed, mode, n_robots, float(clock_s)
        self.kinematic, self.flush = kinematic, flush
        self.radio_range, self.radio_loss = radio_range, float(radio_loss or 0.0)
        self.scenario = sc = GameScenario.sample(seed, n_robots, n_beacons)
        self.nb = len(sc.beacons)
        self.reflex = None
        self.contacts = None
        if kinematic:
            self.sim = KinematicSim(sc.starts, sc.patches)
            if reflex:
                self.reflex = KinematicReflex(self.sim)
        else:
            from fleet_sim import FleetSim  # noqa: PLC0415

            self.sim = FleetSim(sc.starts, sc.patches, seed=seed, ice_mu=ice_mu, snow_mu=snow_mu, flush=flush)
            if reflex:
                from fleet_reflex import IceReflex  # noqa: PLC0415

                self.reflex = IceReflex(self.sim)
            self.contacts = _Contacts(self.sim)
        if MODES[mode]["radio"] and (radio_range is not None or self.radio_loss > 0.0):
            from fleet_comms import LossyBus  # noqa: PLC0415  (the radio study's bus: a range, and independent packet loss)

            self.bus = LossyBus(n_robots, loss=self.radio_loss, range_m=radio_range, seed=seed, sim=self.sim)
        else:
            self.bus = Bus(n_robots, on=MODES[mode]["radio"])
        self.agents = [GameAgent(r, n_robots, sc.starts[r][0], mode, n_beacons) for r in range(n_robots)]
        self.sensor = MultiTransceiver(sc.beacons, seed)
        self.t = 0
        self.t_end = int(round(self.clock_s * POLICY_HZ))
        self.dig_ticks = int(round(self.rules.dig_s * POLICY_HZ))
        self.done = False
        self.ended = None
        # the referee's book
        self.t_heard = [None] * self.nb
        self.t_found = [None] * self.nb
        self.found_error = [None] * self.nb
        self.t_rescued = [None] * self.nb
        self.rescued_by = [None] * self.nb
        self._dig = [0] * self.nb  # ticks the dig at each beacon has run: the third-longest unbroken hold there
        self._hold = np.zeros((n_robots, self.nb), dtype=np.int64)  # ticks each robot has held at each beacon without a break
        self._cmd = np.zeros((n_robots, 3), dtype=np.float32)  # what each robot's legs were last told
        self._xy = [collections.deque(maxlen=HOLD_WINDOW + 1) for _ in range(n_robots)]
        self.hold_breaks = 0  # holds of a second or more that ended only because the robot moved more than HOLD_STEP
        self._notice = [False] * n_robots
        self._pending_ice = [None] * n_robots
        self._last_wz = np.zeros(n_robots, dtype=np.float32)
        self._link_until = {}
        self._stall = 0
        self._was_down = np.zeros(n_robots, dtype=bool)
        self._own_role = ["sweep"] * n_robots
        self._teams = [None] * self.nb
        self._touch_last = {}  # pair -> last tick in contact
        self.track = []
        self.events = []
        self.falls = []
        self.ice_events = []
        self.v_cmd_max = 0.0
        self.v_over_ticks = 0
        self.contact = {"pair_ticks": 0, "episodes": 0, "standing_pair_ticks": 0, "standing_episodes": 0,
                        "near_beacon_pair_ticks": 0, "near_beacon_standing_pair_ticks": 0, "near_beacon_standing_episodes": 0}  # fmt: skip
        self.min_sep = math.inf
        self.metres = np.zeros(n_robots)
        self._last_xy = [None] * n_robots
        self.probe = RoundProbe(self)

    # ---- one tick ----

    def _log(self, ev: str, **kw):
        if len(self.events) < 400:
            self.events.append({"t_s": round(self.t / POLICY_HZ, 2), "ev": ev, **kw})

    def _beacon_of(self, trk) -> int | None:
        """Referee's bookkeeping: which true beacon an agent's track is."""
        if trk is None:
            return None
        d = [math.hypot(trk.x - b[0], trk.y - b[1]) for b in self.scenario.beacons]
        return int(np.argmin(d))

    def tick(self):
        sim, t = self.sim, self.t
        self.bus.begin_tick()
        poses = [sim.pose(r) for r in range(self.n)]
        alive = ~sim.down
        off = {k for k in range(self.nb) if self.t_rescued[k] is not None}
        cmds = np.zeros((self.n, 3), dtype=np.float32)
        outboxes = []
        for r, agent in enumerate(self.agents):
            readings = []
            if not sim.down[r]:
                tagged = self.sensor.read_tagged(poses[r][0], poses[r][1], off)
                for _rng, _est, k in tagged:
                    if self.t_heard[k] is None:
                        self.t_heard[k] = t
                        self._log("heard", beacon=k, robot=r)
                readings = [(a, b) for a, b, _k in tagged]
            cmd, out = agent.step(t, poses[r], bool(sim.down[r]), readings, self.bus.drain(r), self._pending_ice[r], notice=self._notice[r])
            self._pending_ice[r] = None
            self._notice[r] = False
            cmds[r] = cmd
            outboxes.append(out)
            self._own_role[r] = agent.role
            for m in out:
                if m["type"] == "FOUND":
                    k = self._beacon_of(agent.task)
                    if k is not None and self.t_found[k] is None:
                        b = self.scenario.beacons[k]
                        self.t_found[k] = t
                        self.found_error[k] = round(math.hypot(m["x"] - b[0], m["y"] - b[1]), 2)
                        self._log("found", beacon=k, robot=r, error_m=self.found_error[k])
        v = float(np.abs(cmds[:, 0]).max()) if self.n else 0.0
        self.v_cmd_max = max(self.v_cmd_max, v)
        self.v_over_ticks += int((np.hypot(cmds[:, 0], cmds[:, 1]) > fs.V_SWEEP + 1e-6).sum())
        step = 3.0 / POLICY_HZ  # yaw-rate slew limit, as in Mission.tick
        cmds[:, 2] = np.clip(cmds[:, 2], self._last_wz - step, self._last_wz + step)
        self._last_wz = cmds[:, 2].copy()
        for r, out in enumerate(outboxes):  # delivered next tick: one tick of radio latency
            for m in out:
                self.bus.send(r, m, alive)
        if self.reflex is not None:
            cmds, events = self.reflex.filter(cmds)
            for e in events:
                r = e["robot"]
                self._pending_ice[r] = e
                a = self.agents[r]
                knew = any(math.hypot(h[0] - e["x"], h[1] - e["y"]) < h[2] + 0.5 for h in a.hazards)
                rec = {"t_s": round(t / POLICY_HZ, 1), "robot": r, "x": round(e["x"], 2), "y": round(e["y"], 2), "knew_hazard": bool(knew),
                       "role": self._own_role[r], "task": self._beacon_of(a.task)}  # fmt: skip
                self.ice_events.append(rec)
                self._log("ice", **{k: v for k, v in rec.items() if k != "t_s"})
            for r in range(self.n):
                if self.reflex.active[r] and not sim.down[r]:
                    self.agents[r].role = "backoff"
        for pair in self.bus.links:
            self._link_until[pair] = self.t + POLICY_HZ // 2
        self._cmd = np.array(cmds, dtype=np.float32).reshape(self.n, 3)
        sim.step(cmds)
        self.t += 1
        self._referee()
        self.probe.after_tick()

    def _referee(self):
        sim, sc = self.sim, self.scenario
        poses = [sim.pose(r) for r in range(self.n)]
        if self.t % 10 == 0:
            self.track.append([(p[0], p[1]) if not sim.down[r] else None for r, p in enumerate(poses)])
        for r, p in enumerate(poses):
            if not sim.down[r]:
                if self._last_xy[r] is not None:
                    self.metres[r] += math.hypot(p[0] - self._last_xy[r][0], p[1] - self._last_xy[r][1])
                self._last_xy[r] = (p[0], p[1])

        # contact between robots, from the engine
        touching = self.contacts.pairs() if self.contacts is not None else set()
        c = self.contact
        for i, j in touching:
            both = not sim.down[i] and not sim.down[j]
            mx, my = 0.5 * (poses[i][0] + poses[j][0]), 0.5 * (poses[i][1] + poses[j][1])
            near = any(math.hypot(mx - b[0], my - b[1]) < 3.0 for b in sc.beacons)
            new = self.t - self._touch_last.get((i, j), -10**9) > POLICY_HZ  # apart for a second: a new episode
            c["pair_ticks"] += 1
            c["episodes"] += new
            c["standing_pair_ticks"] += both
            c["standing_episodes"] += new and both
            c["near_beacon_pair_ticks"] += near
            c["near_beacon_standing_pair_ticks"] += near and both
            c["near_beacon_standing_episodes"] += new and near and both
            if new:
                self._log("contact", robots=[i, j], standing=bool(both), near_beacon=bool(near),
                          roles=[self._own_role[i], self._own_role[j]])  # fmt: skip
            self._touch_last[(i, j)] = self.t
        up = [r for r in range(self.n) if not sim.down[r]]
        for a_i, r in enumerate(up):
            for q in up[a_i + 1 :]:
                self.min_sep = min(self.min_sep, math.hypot(poses[r][0] - poses[q][0], poses[r][1] - poses[q][1]))

        # falls
        for r in range(self.n):
            if sim.down[r] and not self._was_down[r]:
                self._was_down[r] = True
                a = self.agents[r]
                x, y = poses[r][0], poses[r][1]
                k = self._beacon_of(a.task)
                role = self._own_role[r]
                phase = ("dig" if role == "hold" else "converging") if k is not None else ("search" if a.pass2 else "sweep")
                mates = [math.hypot(poses[q][0] - x, poses[q][1] - y) for q in range(self.n) if q != r]
                patch = next((i for i, p in enumerate(sc.patches) if p.contains(x, y, margin=0.6)), None)
                rec = {
                    "t_s": round(self.t / POLICY_HZ, 1), "robot": r, "x": round(x, 2), "y": round(y, 2), "role": role, "phase": phase,
                    "task": k, "reflex_active": bool(self.reflex is not None and self.reflex.active[r]), "patch": patch,
                    "knew_hazard": any(math.hypot(h[0] - x, h[1] - y) < h[2] + 0.5 for h in a.hazards),
                    "to_task_beacon_m": None if k is None else round(math.hypot(x - sc.beacons[k][0], y - sc.beacons[k][1]), 2),
                    "nearest_mate_m": round(min(mates), 2) if mates else None,
                    "touching": sorted({q for pair, last in self._touch_last.items() if r in pair and self.t - last <= POLICY_HZ for q in pair if q != r}),
                }  # fmt: skip
                self.falls.append(rec)
                self._log("fall", **{kk: v for kk, v in rec.items() if kk != "t_s"})

        # who is on which beacon, for the log
        for k in range(self.nb):
            if self.t_rescued[k] is not None:
                continue
            members = [r for r in up if self._beacon_of(self.agents[r].task) == k]
            lead = next((r for r in members if self.agents[r].lead), None)
            if (members, lead) != self._teams[k]:
                self._teams[k] = (members, lead)
                self._log("team", beacon=k, robots=members, lead=lead)

        # The dig. A robot is digging at a beacon on this tick if it stands, its task is that beacon, it is
        # within 1.7 m of the TRUE beacon, and it is holding still: its own controller says "hold", its legs
        # are commanded no faster than the station-keeping crawl, and it has not moved more than HOLD_STEP in
        # the last half second. A rescue is three robots that have EACH done that for the dig time without a
        # break, which makes them the same three for the whole of it. If more than three qualify (a swarm),
        # the dig is credited to the three that have held longest, and only they are told.
        for r, p in enumerate(poses):
            self._xy[r].append((p[0], p[1]))
        parked = [not sim.down[r] and self.agents[r].role == "hold" and float(np.hypot(self._cmd[r][0], self._cmd[r][1])) <= HOLD_CMD + 1e-6
                  for r in range(self.n)]  # fmt: skip
        step = [math.hypot(self._xy[r][-1][0] - self._xy[r][0][0], self._xy[r][-1][1] - self._xy[r][0][1]) for r in range(self.n)]
        still = [parked[r] and step[r] <= HOLD_STEP for r in range(self.n)]
        on = [self._beacon_of(self.agents[r].task) if still[r] else None for r in range(self.n)]
        for r in range(self.n):  # a hold of a second or more broken by nothing but the robot's own movement: worth knowing how often
            if parked[r] and not still[r] and self._hold[r].max() >= POLICY_HZ:
                self.hold_breaks += 1
                self._log("moved", robot=r, step_m=round(step[r], 3), held_s=round(float(self._hold[r].max()) / POLICY_HZ, 1))
        for k, b in enumerate(sc.beacons):
            if self.t_rescued[k] is not None:
                continue
            for r in range(self.n):
                digging = on[r] == k and math.hypot(poses[r][0] - b[0], poses[r][1] - b[1]) < ASSEMBLED_WITHIN
                self._hold[r, k] = self._hold[r, k] + 1 if digging else 0
            longest = sorted(range(self.n), key=lambda r: (-self._hold[r, k], r))[:TEAM_SIZE]
            self._dig[k] = int(self._hold[longest[-1], k]) if len(longest) == TEAM_SIZE else 0
            if self._dig[k] >= self.dig_ticks:
                team = sorted(longest)
                self.t_rescued[k] = self.t
                self.rescued_by[k] = team
                self._dig[k] = 0
                self._hold[:, k] = 0
                for r in team:
                    self._notice[r] = True  # the one thing the referee says, and only to the three who dug
                self._log("rescued", beacon=k, robots=team)

        parked = all(self.agents[r].role == "hold" and not self.agents[r].pending for r in up) and not any(self._dig)
        self._stall = self._stall + 1 if parked else 0
        if all(v is not None for v in self.t_rescued):
            self.done, self.ended = True, "all rescued"
        elif len(up) < TEAM_SIZE:
            self.done, self.ended = True, "fewer than three standing"
        elif self.t >= self.t_end:
            self.done, self.ended = True, "clock"
        elif self._stall > STALL_S * POLICY_HZ:
            self.done, self.ended = True, "stalled"

    # ---- score ----

    def score(self) -> dict:
        rescues = sum(v is not None for v in self.t_rescued)
        lost = int(self.sim.down.sum())
        if self.rules.decay:
            pts = [rescue_points(v / POLICY_HZ, self.clock_s) for v in sorted(v for v in self.t_rescued if v is not None)]
            return {"score": round(sum(pts) + PTS_LOST * lost, 1), "rescues": rescues, "time_bonus": 0, "robots_lost": lost, "rescue_points": pts}
        bonus = 0
        if rescues == self.nb:
            bonus = PTS_SECOND * int(math.floor(self.clock_s - max(self.t_rescued) / POLICY_HZ))
        return {"score": PTS_RESCUE * rescues + bonus + PTS_LOST * lost, "rescues": rescues, "time_bonus": bonus, "robots_lost": lost}

    def beacon_states(self) -> list:
        out = []
        for k, b in enumerate(self.scenario.beacons):
            state = "rescued" if self.t_rescued[k] is not None else "found" if self.t_found[k] is not None else "heard" if self.t_heard[k] is not None else "buried"
            out.append((b[0], b[1], state))
        return out

    def overlay(self) -> GameOverlay:
        agents = self.agents
        known = {}
        for a in agents:
            for h in a.hazards:
                known[(round(h[0], 1), round(h[1], 1))] = h
        s = self.score()
        left = max(0.0, self.clock_s - self.t / POLICY_HZ)
        cap = (f"{self.mode}  clock {left:5.1f} s  score {s['score']:4.0f}  rescued {s['rescues']}/{self.nb}"
               f"  standing {int((~self.sim.down).sum())}/{self.n}")  # fmt: skip
        times = [f"{v / POLICY_HZ:.0f}s" for v in sorted(v for v in self.t_rescued if v is not None)]
        if times:
            cap += "  rescues at " + ", ".join(times)
        return GameOverlay(
            field=FIELD,
            beacon=None,
            hazards=list(known.values()),
            links=[pair for pair, until in self._link_until.items() if until >= self.t],
            targets=[a.target for a in agents],
            roles=[a.role for a in agents],
            caption=cap,
            beacons=self.beacon_states(),
        )

    def coverage(self) -> float:
        x0, x1, y0, y1 = FIELD
        gx, gy = np.meshgrid(np.arange(x0 + 0.25, x1, 0.5), np.arange(y0 + 0.25, y1, 0.5))
        seen = np.zeros(gx.shape, dtype=bool)
        for row in self.track:
            for p in row:
                if p is not None:
                    seen |= (gx - p[0]) ** 2 + (gy - p[1]) ** 2 <= SENSE_RANGE**2
        return float(seen.mean())

    def result(self) -> dict:
        def secs(v):
            return None if v is None else round(v / POLICY_HZ, 1)

        s = self.score()
        ran = self.t / POLICY_HZ
        c = self.contact
        return {
            "seed": self.seed, "mode": self.mode, "robots": self.n, "clock_s": self.clock_s, "reflex": self.reflex is not None,
            "rules": self.rules.name, "dig_s": self.rules.dig_s, "n_beacons": self.nb, "radio_range": self.radio_range, "radio_loss": self.radio_loss,
            **s,
            "t_rescues_s": sorted(secs(v) for v in self.t_rescued if v is not None),
            # A round lasts until the last rescue, until fewer than three stand, or until the clock runs out.
            # A round stopped early because everyone was parked for good ("stalled") would have run out the clock.
            "round_s": round(self.clock_s if self.ended in ("clock", "stalled") else ran, 1),
            "simulated_s": round(ran, 1),
            "ended": self.ended,
            "beacons": [[round(v, 2) for v in b] for b in self.scenario.beacons],
            "t_heard_s": [secs(v) for v in self.t_heard],
            "t_found_s": [secs(v) for v in self.t_found],
            "found_error_m": self.found_error,
            "t_rescued_s": [secs(v) for v in self.t_rescued],
            "rescued_by": self.rescued_by,
            "falls": self.falls,
            "ice_events": len(self.ice_events),
            "ice_events_on_mapped_ice": sum(e["knew_hazard"] for e in self.ice_events),
            "contact_s": round(c["pair_ticks"] / POLICY_HZ, 2),
            "contact_episodes": int(c["episodes"]),
            "contact_standing_s": round(c["standing_pair_ticks"] / POLICY_HZ, 2),
            "contact_standing_episodes": int(c["standing_episodes"]),
            "contact_near_beacon_s": round(c["near_beacon_pair_ticks"] / POLICY_HZ, 2),
            "contact_near_beacon_standing_s": round(c["near_beacon_standing_pair_ticks"] / POLICY_HZ, 2),
            "contact_near_beacon_standing_episodes": int(c["near_beacon_standing_episodes"]),
            "min_sep_m": None if math.isinf(self.min_sep) else round(self.min_sep, 2),
            "v_cmd_max": round(self.v_cmd_max, 3),
            "v_over_limit_ticks": self.v_over_ticks,
            "robot_metres": round(float(self.metres.sum()), 1),
            "coverage": round(self.coverage(), 3),
            "messages": self.bus.sent,
            "task_switches": sum(a.switches for a in self.agents),
            "hold_breaks": self.hold_breaks,
            "gave_up": [{"t_s": round(t / POLICY_HZ, 1), "robot": a.id, "beacon": self._beacon_of(Track(bx, by, 0.0, 0, 0, 0)),
                         "x": round(x, 2), "y": round(y, 2)} for a in self.agents for t, bx, by, x, y in a.gave_up],  # fmt: skip
            "kinematic": self.kinematic,
            "probe": self.probe.report(),
            "events": self.events,
        }


# -- measuring a round, without touching it -----------------------------------


class RoundProbe:
    """Read-only bookkeeping on a round, for the tables. `after_tick()` once per `Game.tick()`.

    It reads the referee's truth and the agents' state and changes nothing, and
    it uses only what `fleet_game_base.Game` also has, so rounds played by the
    file as it was can be measured with the same ruler.

    agreement   On each tick, every standing robot's allocation (`team_view`)
                with beacons mapped to the true ones: do they all say the same
                robots are on the same beacons? `disagree_ticks / ticks` is the
                share the evaluation quotes (66 % on a 5 m radio).
    crowding    The most robots whose own task was one beacon at once.
    stuck       A robot with a task that is not at its beacon yet (outside
                ASSEMBLED_WITHIN of the true one) and has not come STUCK_M
                nearer to it, in a straight line, for more than STUCK_S. One
                episode per spell, with how long it lasted and how it ended.
                In `swarm` this also counts robots queueing outside a full
                ring; it is meant for the strategies that send three.
    hold step   How far a robot whose role is "hold", within 1.7 m of a beacon
                that is not out yet, moves in half a second: what "holding
                still" has to allow. `settled` leaves out the first second
                after the role became "hold", which is the walk-in.
    """

    STUCK_S, STUCK_M = 10.0, 0.5

    def __init__(self, game):
        self.g = game
        self.ticks = self.disagree = self.disagree_after_heard = 0
        self.max_on_one = 0
        self.over_three_ticks = 0
        self._stuck = {}
        self.episodes = []
        self._xy = [[] for _ in range(game.n)]
        self.hold_step = np.zeros((2, 60), dtype=np.int64)  # 1 cm bins of displacement over half a second; the last bin is "more"
        self.hold_step_max = [0.0, 0.0]
        self._held = [0] * game.n

    def _close(self, r: int, how: str):
        st = self._stuck.pop(r, None)
        if st is not None and st["open"] is not None:
            st["open"]["ended"] = how

    def after_tick(self):
        g = self.g
        sim, t = g.sim, g.t
        beacons = g.scenario.beacons
        up = [r for r in range(g.n) if not sim.down[r]]
        poses = [sim.pose(r) for r in range(g.n)]
        self.ticks += 1
        views = []
        for r in up:
            a = g.agents[r]
            true = {k.age_key(): g._beacon_of(k) for k in a.tracks}
            views.append({q: true.get(key, key) for q, (key, _lead) in a.team_view.items() if key is not None})
        if len(views) >= 2 and any(v != views[0] for v in views[1:]):
            self.disagree += 1
            self.disagree_after_heard += any(v is not None for v in g.t_heard)
        own = {r: g._beacon_of(g.agents[r].task) for r in up}
        counts = [sum(1 for r in up if own[r] == k) for k in range(g.nb) if g.t_rescued[k] is None]
        if counts:
            self.max_on_one = max(self.max_on_one, max(counts))
            self.over_three_ticks += max(counts) > TEAM_SIZE

        for r in range(g.n):
            k = own.get(r)
            if k is not None and g.t_rescued[k] is not None:
                k = None
            d = None if k is None else math.hypot(poses[r][0] - beacons[k][0], poses[r][1] - beacons[k][1])
            st = self._stuck.get(r)
            if k is None or d < ASSEMBLED_WITHIN:
                self._close(r, "fell" if sim.down[r] else "at the beacon" if k is not None else "off the team")
                continue
            if st is None or st["beacon"] != k:
                self._close(r, "another beacon")
                st = self._stuck[r] = {"beacon": k, "best": d, "t_best": t, "open": None}
            elif d < st["best"] - self.STUCK_M:
                if st["open"] is not None:
                    st["open"]["ended"] = "moved on"
                st.update(best=d, t_best=t, open=None)
            elif st["open"] is None and t - st["t_best"] > self.STUCK_S * POLICY_HZ:
                st["open"] = {"robot": r, "beacon": k, "from_s": round(st["t_best"] / POLICY_HZ, 1), "stuck_s": 0.0, "to_beacon_m": round(d, 2),
                              "x": round(poses[r][0], 2), "y": round(poses[r][1], 2), "ended": "round over"}  # fmt: skip
                self.episodes.append(st["open"])
            if st["open"] is not None:
                st["open"]["stuck_s"] = round((t - st["t_best"]) / POLICY_HZ, 1)

        for r in range(g.n):
            h = self._xy[r]
            h.append((poses[r][0], poses[r][1]))
            if len(h) > POLICY_HZ // 2 + 1:
                h.pop(0)
            self._held[r] = self._held[r] + 1 if r in own and g.agents[r].role == "hold" else 0
            if self._held[r] and len(h) == POLICY_HZ // 2 + 1 and any(
                g.t_rescued[k] is None and math.hypot(poses[r][0] - b[0], poses[r][1] - b[1]) < ASSEMBLED_WITHIN for k, b in enumerate(beacons)
            ):
                step = math.hypot(h[-1][0] - h[0][0], h[-1][1] - h[0][1])
                for i in range(1 + (self._held[r] > POLICY_HZ)):
                    self.hold_step[i, min(int(step * 100), self.hold_step.shape[1] - 1)] += 1
                    self.hold_step_max[i] = max(self.hold_step_max[i], step)

    def report(self) -> dict:
        def steps(i):
            cum = np.cumsum(self.hold_step[i])
            n = int(cum[-1])
            q = [None if n == 0 else round(0.01 * (int(np.searchsorted(cum, p * n)) + 1), 2) for p in (0.5, 0.99, 0.999)]
            return {"samples": n, "p50": q[0], "p99": q[1], "p999": q[2], "max": round(self.hold_step_max[i], 3),
                    "over_10cm": int(self.hold_step[i][10:].sum()), "over_15cm": int(self.hold_step[i][15:].sum())}  # fmt: skip

        return {
            "ticks": self.ticks,
            "disagree_ticks": int(self.disagree),
            "disagree_ticks_after_first_heard": int(self.disagree_after_heard),
            "disagree_share": round(self.disagree / max(self.ticks, 1), 4),
            "max_on_one_beacon": int(self.max_on_one),
            "over_three_on_one_ticks": int(self.over_three_ticks),
            "stuck": self.episodes,
            "stuck_episodes": len(self.episodes),
            "stuck_s": round(sum(e["stuck_s"] for e in self.episodes), 1),
            "hold_step_m": steps(0),
            "hold_step_settled_m": steps(1),
        }


# -- running, filming, tables -------------------------------------------------


def make_film(sim, path):
    """A `FleetFilm` that draws every beacon of the game. `film_fleet.py` is not edited: its
    one-beacon overlay is left empty and the beacons are drawn as two more batches."""
    import warp as wp  # noqa: PLC0415

    import film_fleet as ff  # noqa: PLC0415

    colours = {"buried": ff.BEACON_BURIED, "heard": (0.95, 0.45, 0.10), "found": ff.BEACON_FOUND, "rescued": (0.10, 0.75, 0.30)}

    class GameFilm(ff.FleetFilm):
        def _draw_overlay(self, ov, base):
            super()._draw_overlay(ov, base)
            v = self.viewer
            k = 1.0 if self.camera == "wide" else 0.7
            starts, ends, lcols, pts, radii, pcols = [], [], [], [], [], []
            for bx, by, state in getattr(ov, "beacons", ()):
                c = colours[state]
                if state in ("found", "rescued"):  # a pole with a ball on it; green once the victim is out
                    top = (bx, by, 1.9)
                    starts.append((bx, by, 0.0)), ends.append(top), lcols.append(c)
                    pts.append(top), radii.append(0.20 * k), pcols.append(c)
                    rings = (0.45, 0.80) if state == "found" else (0.45, 0.80, ASSEMBLED_WITHIN)
                else:  # half buried; orange once somebody has heard it
                    pts.append((bx, by, 0.02)), radii.append(0.13 * k), pcols.append(c)
                    rings = (0.30,)
                for rr in rings:
                    a, b = ff._circle(bx, by, rr, ff.GROUND_Z)
                    starts.extend(a), ends.extend(b), lcols.extend([c] * len(a))
            dev = v.device
            if starts:
                v.log_lines("/game/lines", wp.array(np.asarray(starts, dtype=np.float32), dtype=wp.vec3, device=dev),
                            wp.array(np.asarray(ends, dtype=np.float32), dtype=wp.vec3, device=dev),
                            wp.array(np.asarray(lcols, dtype=np.float32), dtype=wp.vec3, device=dev))  # fmt: skip
            if pts:
                xf = np.zeros((len(pts), 7), dtype=np.float32)
                xf[:, :3], xf[:, 6] = pts, 1.0
                v.log_instances(
                    "/game/balls", "/fleet/ball_mesh", wp.array(xf, dtype=wp.transform, device=dev),
                    wp.array(np.repeat(np.asarray(radii, dtype=np.float32)[:, None], 3, axis=1), dtype=wp.vec3, device=dev),
                    wp.array(np.asarray(pcols, dtype=np.float32), dtype=wp.vec3, device=dev),
                    wp.array(np.tile(np.float32([[0.9, 0.0, 0.0, 0.0]]), (len(pts), 1)), dtype=wp.vec4, device=dev),
                )  # fmt: skip

    return GameFilm(sim, path, field=FIELD)


def run(seed: int, mode: str = "team", n_robots: int = N_ROBOTS, clock_s: float | None = None, reflex: bool = True, flush: bool = False,
        kinematic: bool = False, film: str | None = None, rules: str = "classic", radio_range: float | None = None, radio_loss: float = 0.0) -> dict:  # fmt: skip
    t0 = time.time()
    game = Game(seed, mode, n_robots, clock_s, reflex, flush=flush, kinematic=kinematic, rules=rules, radio_range=radio_range, radio_loss=radio_loss)
    writer = make_film(game.sim, film) if film else None
    tail = 0
    while tail < 2 * POLICY_HZ:  # keep filming two seconds past the end
        if not game.done:
            game.tick()
        elif writer is None:
            break
        else:
            game.sim.step(np.zeros((n_robots, 3), dtype=np.float32))
            tail += 1
        if writer is not None and game.sim.t % 2 == 0:
            writer.frame(game.overlay())
    r = game.result()
    r.update(flush=flush, v_sweep=fs.V_SWEEP, wall_s=round(time.time() - t0, 1))
    if writer is not None:
        r["frames"] = writer.close()
    return r


def _median(xs):
    return None if not xs else round(float(np.median(xs)), 1)


def bootstrap_mean(xs, n: int = 10000, seed: int = 20261129) -> list:
    """95 % percentile-bootstrap interval for the mean of `xs` (resampling rounds)."""
    xs = np.asarray(xs, dtype=float)
    if len(xs) == 0:
        return [None, None]
    means = xs[np.random.default_rng(seed).integers(0, len(xs), size=(n, len(xs)))].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 1), round(float(np.percentile(means, 97.5)), 1)]


def summarise(rows: list) -> dict:
    n = len(rows)
    nb = max((r.get("n_beacons", N_BEACONS) for r in rows), default=N_BEACONS)
    dist = [sum(r["rescues"] == k for r in rows) for k in range(nb + 1)]
    nth = [[r["t_rescues_s"][k] for r in rows if len(r["t_rescues_s"]) > k] for k in range(nb)]
    falls = [f for r in rows for f in r["falls"]]
    probes = [r["probe"] for r in rows if "probe" in r]
    out = {
        "rounds": n,
        "score_mean": round(float(np.mean([r["score"] for r in rows])), 1),
        "score_ci95": bootstrap_mean([r["score"] for r in rows]),
        "score_median": _median([r["score"] for r in rows]),
        "rescues": sum(r["rescues"] for r in rows),
        "rescues_of": nb * n,
        "rescues_0_1_2_3": dist,
        "all_rescued": dist[nb],
        "robots_lost_per_round": round(float(np.mean([r["robots_lost"] for r in rows])), 2),
        "robots_lost": sum(r["robots_lost"] for r in rows),
        "lost_by_phase": {p: sum(f["phase"] == p for f in falls) for p in ("sweep", "search", "converging", "dig")},
        "t_rescue_median_s": [_median(x) for x in nth],
        "t_rescue_n": [len(x) for x in nth],
        "round_mean_s": round(float(np.mean([r["round_s"] for r in rows])), 1),
        "round_median_s": _median([r["round_s"] for r in rows]),
        "ice_events": sum(r["ice_events"] for r in rows),
        "ice_events_on_mapped_ice": sum(r["ice_events_on_mapped_ice"] for r in rows),
        "contact_standing_s": round(sum(r["contact_standing_s"] for r in rows), 1),
        "contact_standing_episodes": sum(r["contact_standing_episodes"] for r in rows),
        "contact_near_beacon_standing_s": round(sum(r["contact_near_beacon_standing_s"] for r in rows), 1),
        "contact_near_beacon_standing_episodes": sum(r["contact_near_beacon_standing_episodes"] for r in rows),
        "rounds_with_standing_contact": sum(r["contact_standing_episodes"] > 0 for r in rows),
        "contact_all_s": round(sum(r["contact_s"] for r in rows), 1),
        "v_cmd_max": max(r["v_cmd_max"] for r in rows),
        "v_over_limit_ticks": sum(r["v_over_limit_ticks"] for r in rows),
    }
    if probes:
        ticks = sum(p["ticks"] for p in probes)
        out.update(
            disagree_share=round(sum(p["disagree_ticks"] for p in probes) / max(ticks, 1), 4),
            max_on_one_beacon=max(p["max_on_one_beacon"] for p in probes),
            stuck_episodes=sum(p["stuck_episodes"] for p in probes),
            stuck_s=round(sum(p["stuck_s"] for p in probes), 1),
            rounds_with_stuck=sum(p["stuck_episodes"] > 0 for p in probes),
            gave_up=sum(len(r.get("gave_up", ())) for r in rows),
        )
    return out


def sign_test(a: list, b: list) -> dict:
    """Two-sided exact sign test on paired values. Ties are dropped and counted."""
    up = sum(x > y for x, y in zip(a, b))
    dn = sum(x < y for x, y in zip(a, b))
    m = up + dn
    p = 1.0 if m == 0 else min(1.0, 2.0 * sum(math.comb(m, i) for i in range(min(up, dn) + 1)) / 2**m)
    return {"n": len(a), "a_higher": up, "b_higher": dn, "ties": len(a) - m, "p": round(p, 5)}


def paired(rows_a: list, rows_b: list) -> dict:
    a = {r["seed"]: r for r in rows_a}
    b = {r["seed"]: r for r in rows_b}
    seeds = sorted(set(a) & set(b))
    out = {"seeds": [seeds[0], seeds[-1]] if seeds else [], "n": len(seeds)}
    for key in ("score", "rescues", "robots_lost"):
        out[key] = sign_test([a[s][key] for s in seeds], [b[s][key] for s in seeds])
    both = [s for s in seeds if a[s]["rescues"] == len(a[s]["beacons"]) and b[s]["rescues"] == len(b[s]["beacons"])]
    out["round_s_where_both_rescued_all"] = sign_test([-a[s]["round_s"] for s in both], [-b[s]["round_s"] for s in both])  # higher = faster
    diff = [a[s]["score"] - b[s]["score"] for s in seeds]
    out["mean_score_difference"] = round(float(np.mean(diff)), 1) if seeds else None
    out["mean_score_difference_ci95"] = bootstrap_mean(diff)
    return out


def table(summary: dict) -> str:
    head = (f"{'strategy':<34}{'n':>3} {'score':>7} {'95 % interval':>16} {'rescues':>8} {'0/1/2/..':>10} {'lost':>5} {'median s of each rescue':>24} "
            f"{'round s':>8} {'contact s':>10} {'stuck':>6} {'disagree':>9}")  # fmt: skip
    lines = [head]
    for name, s in summary.items():
        t = " / ".join("-" if v is None else f"{v:.0f}" for v in s["t_rescue_median_s"])
        ci = "[" + ", ".join("-" if v is None else f"{v:.1f}" for v in s["score_ci95"]) + "]"
        stuck = "-" if "stuck_episodes" not in s else str(s["stuck_episodes"])
        dis = "-" if "disagree_share" not in s else f"{100 * s['disagree_share']:.1f} %"
        lines.append(
            f"{name:<34}{s['rounds']:>3} {s['score_mean']:>7.1f} {ci:>16} {str(s['rescues']) + '/' + str(s['rescues_of']):>8} "
            f"{'/'.join(str(v) for v in s['rescues_0_1_2_3']):>10} {s['robots_lost']:>5} "
            f"{t:>24} {s['round_mean_s']:>8.1f} {s['contact_standing_s']:>10.1f} {stuck:>6} {dis:>9}"
        )
    return "\n".join(lines)


def cell_name(r: dict) -> str:
    """The cell a round belongs to in a table: strategy, team size, and whatever is not the default."""
    name = f"{r['mode']} n={r['robots']}"
    if r.get("rules", "classic") != "classic":
        name += f" {r['rules']}"
    if r.get("radio_range") is not None:
        name += f" radio {r['radio_range']:g} m"
    if r.get("radio_loss"):
        name += f" loss {r['radio_loss']:g}"
    if r.get("module", "fleet_game") != "fleet_game":
        name += " (base file)"
    return name


def load_rows(path) -> list:
    """Rounds from a result file: this script's JSON, or one round per line."""
    text = pathlib.Path(path).read_text()
    if str(path).endswith(".jsonl"):
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)["rows"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=500, help="first level. 500-599 and 700-719 were used to build the game")
    ap.add_argument("--robots", type=int, default=N_ROBOTS)
    ap.add_argument("--rules", default="classic", choices=tuple(RULES), help="`classic` is the game as first scored; `hard` is the one that tests the allocation")
    ap.add_argument("--clock", type=float, default=None, metavar="S", help="round length, simulated seconds (default: the rules' own)")
    ap.add_argument("--mode", default="all", choices=("all", *MODES), help="`all` is the league: " + ", ".join(LEAGUE))
    ap.add_argument("--radio-range", type=float, default=None, metavar="M", help="a message reaches only robots within this distance of its sender")
    ap.add_argument("--radio-loss", type=float, default=0.0, metavar="P", help="each receiver misses each message with this probability")
    ap.add_argument("--reflex", dest="reflex", action="store_true", default=True, help="slip reflex on every robot (the default)")
    ap.add_argument("--no-reflex", dest="reflex", action="store_false")
    ap.add_argument("--flush", action="store_true", help="ice level with the snow. Use with --sweep-speed 0.35")
    ap.add_argument("--sweep-speed", type=float, default=None, metavar="M_S", help=f"walking speed commanded, default {fs.V_SWEEP}")
    ap.add_argument("--film", type=int, default=None, metavar="SEED", help="render one round instead of scoring")
    ap.add_argument("--kinematic", action="store_true", help="no physics: point robots, for developing the rules. Not a result")
    ap.add_argument("--table", nargs="+", default=None, metavar="FILE", help="print the league table and paired tests from result files (.json or .jsonl)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.sweep_speed is not None:
        fs.V_SWEEP = args.sweep_speed  # RobotAgent reads it from its own module

    if args.table:
        cells = {}
        for f in args.table:
            for r in load_rows(f):
                cells.setdefault(cell_name(r), []).append(r)
        summary = {k: summarise(v) for k, v in cells.items()}
        print(table(summary))
        names = list(cells)
        tests = {}
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                p = paired(cells[a], cells[b])
                if p["n"]:
                    tests[f"{a} vs {b}"] = p
                    print(f"\n{a} vs {b}: {json.dumps(p)}")
        if args.out:
            pathlib.Path(args.out).write_text(json.dumps({"files": args.table, "cells": summary, "paired": tests,
                                                          "levels": {k: sorted(r["seed"] for r in v) for k, v in cells.items()}}, indent=1))  # fmt: skip
            print(f"\nwrote {args.out}")
        return 0

    rules = RULES[args.rules]
    clock = rules.clock_s if args.clock is None else args.clock
    if args.film is not None:
        mode = "team" if args.mode == "all" else args.mode
        out = args.out or f"demo/newton_game_seed{args.film}_{mode}.mp4"
        r = run(args.film, mode, args.robots, clock, args.reflex, args.flush, args.kinematic, film=out, rules=args.rules,
                radio_range=args.radio_range, radio_loss=args.radio_loss)  # fmt: skip
        r.pop("events")
        print(json.dumps(r))
        print(f"wrote {out}")
        return 0

    modes = LEAGUE if args.mode == "all" else (args.mode,)
    rows = []
    t0 = time.time()
    for seed in range(args.seed_start, args.seed_start + args.seeds):
        for mode in modes:
            r = run(seed, mode, args.robots, clock, args.reflex, args.flush, args.kinematic, rules=args.rules,
                    radio_range=args.radio_range, radio_loss=args.radio_loss)  # fmt: skip
            rows.append(r)
            print(json.dumps({k: v for k, v in r.items() if k not in ("events", "probe")}), flush=True)
    summary = {m: summarise([r for r in rows if r["mode"] == m]) for m in modes}
    print()
    print(table(summary))
    for i, a in enumerate(modes):
        for b in modes[i + 1 :]:
            print(f"\n{a} vs {b}:", json.dumps(paired([r for r in rows if r["mode"] == a], [r for r in rows if r["mode"] == b])))
    out = pathlib.Path(args.out) if args.out else pathlib.Path(__file__).resolve().parent / "results" / (
        f"fleet_game_{args.mode}_n{args.robots}_from{args.seed_start}" + ("" if args.rules == "classic" else f"_{args.rules}")
        + ("_kinematic" if args.kinematic else "") + ".json"
    )  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "game": "Snowfield Rescue", "rules": dataclasses.asdict(rules), "robots": args.robots, "clock_s": clock, "beacons": rules.n_beacons,
        "dig_s": rules.dig_s, "radio_range": args.radio_range, "radio_loss": args.radio_loss,
        "points": ({"rescue_at_t0": PTS_RESCUE, "rescue_at_clock": 0, "robot_lost": PTS_LOST} if rules.decay else
                   {"rescue": PTS_RESCUE, "second_left_if_all_rescued": PTS_SECOND, "robot_lost": PTS_LOST}),
        "field": FIELD, "sense_range": SENSE_RANGE, "ice_mu": ICE_MU, "snow_mu": SNOW_MU, "reflex": args.reflex, "flush": args.flush,
        "v_sweep": fs.V_SWEEP, "seed_start": args.seed_start, "seeds": args.seeds, "kinematic": args.kinematic,
        "summary": summary, "rows": rows,
    }, indent=1))  # fmt: skip
    print(f"\nwrote {out}  ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

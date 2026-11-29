# Snowfield Rescue

A scored game for a team of robot agents. Six Unitree G1 humanoids search a
snowfield for three buried avalanche beacons and dig each one out, against a
clock. It is built on the fleet in [FLEET.md](FLEET.md): the same simulated
robots, the same learned walking policy, the same hidden ice, the same slip
reflex. What is new is the question a single beacon never asked: with several
victims and a dig that takes exactly three robots, who goes where.

![One round, strategy "team"](demo/newton_game_seed540_team.png)

Level 540, six robots. The line sweeps up the field, two beacons are heard
within seconds of each other and the team splits three and three (rescues at
39 s and 41 s), then three robots walk to the last beacon (59 s). The stars
are beacons, the blue squares are ice the robots cannot see, each line is one
robot's track.

## The rules

| | |
|---|---|
| Field | 12 x 14 m of snow with three hidden ice patches |
| Victims | 3 buried beacons, at least 4 m apart |
| Team | 6 robots (4 also works), each its own agent |
| Clock | 180 simulated seconds |
| A rescue | 3 robots standing and holding within 1.7 m of a beacon for 5 s |
| A fall | The robot is out for the round |
| Round over | All three rescued, the clock runs out, or fewer than 3 robots stand |

Score for a round:

| | Points |
|---|---|
| Each rescue | +100 |
| Each whole second left on the clock, if all three are rescued | +1 |
| Each robot lost | -30 |

One level is one seed. The ice and the first beacon are the ones
`fleet_search.py` draws for that seed.

## What an agent knows

There is no central planner. Each robot decides its own walking command from:

- its own pose and its own slip reflex;
- its own transceiver: a range and a bearing to every beacon within 2 m that
  is still switched on, with no name attached;
- its radio inbox;
- the rules, including that there are three victims.

The referee knows where the beacons and the ice are. It tells the robots one
thing, and only the three that dug: "the beacon you are standing on has gone
silent". They pass it on by radio. A beacon has no identity for the agents
beyond where it is: two position estimates within 2 m are the same burial.

## The three strategies

The same levels are played by each. This is the league.

- **team**: three robots dig, the rest keep searching. Every robot evaluates
  the same rule on what has been said on the radio and reads off its own row,
  so the team agrees without a leader.
- **swarm**: radio on, simplest allocation. Every robot that hears of a
  beacon goes to it; when it is out, everyone goes back to searching.
- **solo**: radio off. Each robot stands on the first beacon it hears.

The `team` rule, in order:

1. **Capacity.** With six standing, two digs can be staffed at once; with
   three to five, one.
2. **Which beacons.** Those with the most robots already on them, then the
   oldest. Work in progress is never dropped for a newer signal.
3. **Who.** A dig starts when its third robot arrives. Of every way to give
   each chosen beacon three robots, take the one where the farthest members
   have the least to walk.
4. **Stick.** The announced split is kept unless a better one is more than
   1 m shorter. A parked robot never moves.
5. **Everyone else searches.** A robot that leaves the line for a dig keeps
   its lane, so the sweepers do not re-split the field.

## Results

Levels 540-559, twenty rounds per row, the same levels in each, 180 s clock,
reflex on, default ice. The levels were not used while building the game and
were scored once. Rows are in `newton_track/results/fleet_game_*_from540.json`.
Mission code at commit ed9062e.

| Strategy | Mean score | Rescued | Rounds with all three | Robots lost in 20 rounds | Median s of 1st / 2nd / 3rd rescue | Mean round s |
|---|---|---|---|---|---|---|
| team, 6 robots | 418.4 | 60/60 | 20/20 | 1 | 26.1 / 45.4 / 57.8 | 59.5 |
| swarm, 6 robots | 396.2 | 60/60 | 20/20 | 4 | 28.6 / 50.5 / 75.7 | 77.3 |
| solo, 6 robots | 29.5 | 8/60 | 0/20 | 7 | 45.0 / 64.4 / - | 180.0 |
| team, 4 robots | 393.8 | 60/60 | 20/20 | 3 | 33.5 / 59.8 / 78.8 | 81.3 |
| team without lane keeping, 6 | 409.1 | 60/60 | 20/20 | 2 | 26.1 / 47.8 / 67.0 | 67.3 |

- **team beats swarm on 19 of 20 levels** (sign test p = 0.00004), by 22
  points on average. Both rescue all three victims in every round, so the
  whole difference is time and robots lost: the third rescue comes at 58 s
  against 76 s.
- **Rescues do not separate them.** 60 of 60 for both. On this field and
  clock the game is won on the clock, not on who gets rescued.
- **Without a radio the game cannot be played.** Three robots must gather, and
  robots that cannot hear each other gather by luck: 8 rescues in 60.
- **Six robots beat four on 17 of 20 levels** (p = 0.003, 25 points). A
  four-robot team scores about the same as a six-robot swarm.
- **Keeping lanes matters.** With the sweepers re-splitting the field each
  time a robot leaves for a dig, the team scores lower on 18 of 20 levels
  (p = 0.00008) and rounds are 7.8 s longer.
- **Robots lost do not separate team from swarm** at this size: fewer on 3
  levels, more on none (p = 0.25).

Robots touching each other, from the physics engine's contact list, standing
robots only:

| Strategy | Seconds in contact | Rounds with contact |
|---|---|---|
| team, 6 robots | 7.8 | 1 of 20 |
| swarm, 6 robots | 129.9 | 12 of 20 |
| team, 4 robots | 22.8 | 5 of 20 |
| solo, 6 robots | 1389 | 20 of 20 |

A swarm crowds the dig. Robots with no radio cannot perceive each other at
all and push each other on the same beacon.

## Running it

`npy` is `~/projects/newton-sandbox/.venv/bin/python`. A six-robot round takes
two to three minutes on a laptop CPU.

```bash
npy newton_track/fleet_game.py --seeds 20 --seed-start 540          # the league: team, swarm, solo
npy newton_track/fleet_game.py --seeds 5 --seed-start 500 --mode team --robots 4
npy newton_track/fleet_game.py --flush --sweep-speed 0.35 --mode team   # ice level with the snow, at its safe speed
npy newton_track/plot_game.py --seed 540 --mode team                # the picture above, no display needed
npy newton_track/fleet_game.py --film 540 --out demo/game_540.mp4   # 3D clip, needs a display
npy newton_track/test_fleet_game.py                                 # 126 rule checks, no physics, 40 s
```

| File | What it is |
|---|---|
| `newton_track/fleet_game.py` | The game: levels, the multi-beacon transceiver, the referee, the agent (`GameAgent`, a subclass of the fleet's `RobotAgent`), the three strategies, the league table. |
| `newton_track/test_fleet_game.py` | Scoring, beacon placement, the transceiver, the allocation rule on hand-built tables, and whole rounds on point robots checking that every robot computes the same allocation on every tick. |
| `newton_track/plot_game.py` | Plays one round and draws it from above. |

## Known faults

- **The allocation measures straight-line distance and does not see mapped
  ice.** On level 546 it picked a robot with a hazard between it and the
  beacon, which turned to and fro for 6 s and then went the long way round. A
  robot 2 m away with a clear path was swapped in 17 s later. This is the one
  level where team scored below swarm.
- **Two helpers released from one dig walk abreast to the next and rub
  shoulders**, 0.35 to 0.4 m apart. The give-way rule only looks ahead. Nobody
  fell from it.
- **Every robot lost went down on ice in the slip reflex's own failure
  modes**, and walking between digs meets ice at an angle more often than the
  sweep does. With four robots, three were lost that way in 20 rounds.
- **A sweeper boxed in by overlapping keep-out zones can walk back down the
  field** (level 505, about 30 s of wandering).

## What is NOT claimed

- **Only a clean radio was played.** Whether the team still agrees on who
  digs under packet loss or a short radio range is untested.
- **Only the default ice.** Ice level with the snow at the safe speed runs
  (`--flush --sweep-speed 0.35`) and was never scored.
- **The table is from mission code at commit ed9062e.** The sweep changed
  after that (robots no longer wait for a teammate that is behind). On the
  current code the rule checks pass, and the first ten levels (540-549) were
  replayed, not as a fresh score: all 30 victims rescued by both strategies,
  team 416.2 and swarm 397.4, team higher on 10 of 10, robots lost 2 and 3.
  The full league was not replayed.
- **Several parts of the allocation rule are not shown to matter**: the 1 m
  stickiness margin, waiting at the next beacon, and the best split against
  "the older beacon takes its three nearest" made no measurable difference.
- **The 3D clip has never been rendered.** The film hook is written and has
  not produced a frame; the machine it was built on had no display.
- **One field size, one victim count, one clock.**

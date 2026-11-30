# Snowfield Rescue

A scored game for a team of robot agents. Six Unitree G1 humanoids search a
snowfield for three buried avalanche beacons and dig each one out, against a
clock. It is built on the fleet in [FLEET.md](FLEET.md): the same simulated
robots, the same learned walking policy, the same hidden ice, the same slip
reflex. What is new is the question a single beacon never asked: with several
victims and a dig that takes exactly three robots, who goes where.

![One round, strategy "team"](demo/newton_game_seed540_team.png)

Level 540, six robots, on the code of commit 4a8dd57. The line sweeps up the field, two
beacons are heard within seconds of each other and the team splits three and
three (rescues at 39 s and 41 s), then three robots walk to the last beacon
(59 s). The stars are beacons, the blue squares are ice the robots cannot see,
each line is one robot's track. The builder's table below was scored on
slightly older code, where the same level went 38 s, 55 s, 56 s.

## The rules

| | |
|---|---|
| Field | 12 x 14 m of snow with three hidden ice patches |
| Victims | 3 buried beacons, at least 4 m apart |
| Team | 6 robots (4 also works), each its own agent |
| Clock | 180 simulated seconds |
| A rescue | 3 robots standing and holding within 1.7 m of a beacon for 5 s |
| A fall | The robot is out for the round |
| Round over | All three rescued, the clock runs out, fewer than 3 robots stand, or every standing robot has been parked for 5 s with no dig running (booked as the full clock) |

Score for a round:

| | Points |
|---|---|
| Each rescue | +100 |
| Each whole second left on the clock, if all three are rescued | +1 |
| Each robot lost | -30 |

One level is one seed. The ice and the first beacon are the ones
`fleet_search.py` draws for that seed.

Those are the **classic** rules, the default. **`--rules hard`** changes three
things and nothing else:

| | Classic | Hard |
|---|---|---|
| Victims | 3 | 4 (where four will not fit 4 m apart, beacons 2-4 are drawn again) |
| Dig | 5 s | 25 s |
| Each rescue | +100, plus 1 per second left if all are out | 100 at t = 0, falling in a straight line to 0 at 180 s; no finishing bonus |
| Each robot lost | -30 | -30 |

The hard rules exist because the classic score cannot see whether the team
agrees on who digs (see the independent evaluation below). They were chosen
on point-robot rounds on levels 500-519 by asking one question: how much does
a 5 m radio, on which robots disagree most of the time, cost the team?

| Candidate rules | Cost of a 5 m radio, mean points | Levels worse / better | p |
|---|---|---|---|
| dig 5 s, 3 victims | 4.8 | 14 / 6 | 0.12 |
| dig 25 s, 3 victims | 6.0 | 13 / 7 | 0.26 |
| dig 5 s, 4 victims | 7.9 | 15 / 4 | 0.02 |
| dig 25 s, 4 victims | 17.3 | 16 / 3 | 0.004 |

The longer dig and the fourth victim only matter together. The decaying score
is needed too: the same rounds scored the classic way show +10.3 (p = 0.06).

**What counts as a dig** (both rule sets): the same three robots for the
whole dig. Each must be standing, have that beacon as its own task, and be
holding by its own controller: commanded at 0.2 m/s or less and moved no more
than 0.15 m in half a second. Parked robots were measured moving at most
0.12 m in half a second; walking at sweep pace is 0.21 m. Only those three are
told the beacon has gone silent.

## What an agent knows

There is no central planner. Each robot decides its own walking command from:

- its own pose and its own slip reflex;
- its own transceiver: a range and a bearing to every beacon within 2 m that
  is still switched on, with no name attached;
- its radio inbox;
- the rules, including that there are three victims.

The referee knows where the beacons and the ice are. It tells the robots one
thing: "the beacon you are standing on has gone silent", and only the three
that dug it out. They pass it on by radio. A beacon has no identity for the agents
beyond where it is: two position estimates within 2 m are the same burial.

## The strategies

The same levels are played by each. This is the league.

- **team**: three robots dig, the rest keep searching. Every robot evaluates
  the same rule on what has been said on the radio and reads off its own row,
  so the team agrees without a leader.
- **near3**: the baseline `team` has to beat. Same capacity and the same order
  of beacons, but each beacon simply takes its three nearest free robots. It
  was the independent evaluator's twenty-line baseline and is now in the
  league.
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
   have the least to walk. "To walk" is the length of the route the robot's
   own planner would take round the ice reported on the radio, not a straight
   line. Every robot files reported ice in the same order, so all hold the
   same map.
4. **Replace a member that is not getting there.** A robot on its way to a dig
   that has not come 0.5 m nearer, by route, in 8 s says so on its heartbeat.
   Every robot then counts it 30 m further from that beacon, and a free robot
   takes its place. A spell in the slip reflex restarts the count.
5. **Stick.** The announced split is kept unless a better one is more than
   1 m shorter. A parked robot never moves.
6. **Everyone else searches.** A robot that leaves the line for a dig keeps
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

What the builder read from this table. **Two of these did not survive an
independent check; see the next section before quoting any of them.**

- **team beats swarm on 19 of 20 levels** (sign test p = 0.00004), by 22
  points on average. Both rescue all three victims in every round, so the
  whole difference is time and robots lost: the third rescue comes at 58 s
  against 76 s.
- **Rescues do not separate them.** 60 of 60 for both. On this field and
  clock the game is won on the clock, not on who gets rescued.
- **Without a radio the game cannot be played.** Three robots must gather, and
  robots that cannot hear each other gather by luck: 8 rescues in 60.
- **Six robots beat four on 17 of 20 levels** (p = 0.003, 25 points).
- ~~A four-robot team scores about the same as a six-robot swarm.~~ Does not
  hold on fresh levels.
- ~~Keeping lanes matters: without it the team scores lower on 18 of 20
  levels.~~ Does not replicate on fresh levels.
- **Robots lost do not separate team from swarm** at this size: fewer on 3
  levels, more on none (p = 0.25).

Robots touching each other, from the physics engine's contact list, standing
robots only:

| Strategy | Robot-pair seconds in contact, summed over the 20 rounds | Rounds with contact |
|---|---|---|
| team, 6 robots | 7.8 | 1 of 20 |
| swarm, 6 robots | 129.9 | 12 of 20 |
| team, 4 robots | 22.8 | 5 of 20 |
| solo, 6 robots | 1389 | 20 of 20 |

A swarm crowds the dig. Robots with no radio cannot perceive each other at
all and push each other on the same beacon.

## What an independent evaluation found

A second agent that did not build the game audited it and played it on levels
nobody had used, on the current code (commit cb8c586). It was asked to find
what is wrong, not to confirm. Rows are in
`newton_track/results/fleet_game_eval.json`.

**The audit.**

- **The agents do not cheat.** Every input to an agent and to the allocation
  rule was traced: no true beacon position, beacon identity, true ice,
  teammate pose or referee state reaches them.
- **The score formula is exactly as stated**, and fallen robots are always
  counted.
- **Every robot computed the same allocation on every tick** of every
  clean-radio round: no disagreement in 792,288 ticks over 220 rounds, falls
  included.
- **The numbers in the builder's table match its raw files.**
- **The rescue test is lenient.** It asks for three robots labelled "holding"
  within 1.7 m for 5 s. Staged on point robots, it also scored three robots
  that rotated in and out during the 5 s, and three that knew nothing of the
  beacon. None of that happened in play.

**The league on fresh levels 580-599**, six robots unless named, twenty rounds
per row (solo ten), 95 % intervals in brackets:

| Strategy | Mean score | Rescued | Robots lost | Median s of 3rd rescue | Mean round s |
|---|---|---|---|---|---|
| team | 415.4 [408.7, 421.6] | 60/60 | 2 | 62.2 | 61.2 |
| near3 (evaluator's baseline) | 417.3 [411.4, 422.3] | 60/60 | 1 | 62.0 | 60.7 |
| swarm | 400.4 [393.1, 406.6] | 60/60 | 3 | 75.2 | 74.7 |
| team without lane keeping | 400.8 [375.8, 417.8] | 59/60 | 4 | 62.1 | 67.8 |
| team, 4 robots | 384.1 [372.2, 394.1] | 60/60 | 6 | 86.5 | 86.5 |
| solo | 7.0 [0, 21] | 1/30 | 1 | - | - |

| Comparison, paired on the same levels | Higher / lower / tie | p | Mean difference |
|---|---|---|---|
| team against swarm | 17 / 2 / 1 | 0.0007 | +15.1 |
| team against near3 | 2 / 3 / 15 | 1.0 | -1.9 |
| near3 against swarm | 18 / 1 / 1 | 0.00008 | +17.0 |
| six robots against four | 19 / 0 / 1 | 0.000004 | +31.4 |
| team against team without lane keeping | 9 / 9 / 2 | 1.0 | +14.7 (median 0) |
| team with 4 against swarm with 6 | 6 / 14 / 0 | 0.12 | -16.3 |

- **team beats swarm, by less than the builder's table said**: 15 points, not
  22. The gap between the two tables is the levels, not the code: replayed on
  the current code, the builder's levels give the same means to within 3
  points.
- **The win is not due to the allocation rule.** A twenty-line baseline, "the
  three nearest robots dig, the rest keep searching", ties the team and is
  identical on 15 of 20 levels. All of the team's lead over the swarm is that
  the swarm stops searching during each dig and hears the third beacon 19 s
  later. What matters is that only three go. Which three, by what rule, does
  not show.
- **"Keeping lanes matters" does not replicate**: 9 higher, 9 lower, 2 ties.
- **A four-robot team is 16 points below a six-robot swarm**, not about the
  same.
- **Six beat four, no radio means no game, and every radio-on round rescued
  all three**: these hold.

**Two conditions the builder never scored**, levels 700-719, twenty rounds
each:

| Condition | Strategy | Mean score | Rescued | Robots lost | Robots disagreeing on who digs |
|---|---|---|---|---|---|
| Flush ice at 0.35 m/s | team | 393.6 | 60/60 | 3 | - |
| Flush ice at 0.35 m/s | swarm | 370.1 | 60/60 | 6 | - |
| Clean radio (reference) | team | 410.4 | 60/60 | 5 | 0 % of ticks |
| 80 % packet loss | team | 416.1 | 60/60 | 0 | 4.1 % of ticks |
| 5 m radio range | team | 413.6 | 60/60 | 1 | 66 % of ticks |

- **On the realistic ground the order holds** (team higher on 16 of 20,
  p = 0.012) and the 180 s clock is enough: the longest round is 102 s.
- **On a short radio the robots disagree on who digs two thirds of the time**,
  and up to six pile onto one beacon. **The score does not move.** So the game
  as scored cannot tell a team that agrees from one that does not.

**The five problems the evaluator ranked highest.**

1. **The headline does not show the allocation rule matters** (above).
2. **A digger that cannot reach its beacon is never replaced.** On one level
   (599, team without lane keeping, in code the team shares) a robot dithered
   between two mapped hazards 5 m from the beacon for over two minutes while
   three teammates stood idle, and the rescue was lost. Milder cases cost 48 s
   and 55 s.
3. **The score cannot see coordination failure.** Rescues are 60 of 60 in
   every radio-on cell, so the 100-point term is a constant and the league is
   decided by about 15 s of clock and the 30-point fall penalty.
4. **Robots walk onto ice that is already on their own map**: 82 of 553 ice
   events, including both robots the team lost on the fresh levels. And falls
   are noise as large as the effects: the same strategy lost 1, 2, 3 and 5
   robots across four sets of twenty rounds.
5. **Several claims in this file were overstated or wrong.** They are
   corrected above.

## Version 2: the faults fixed, and rules that can see coordination

A second builder agent took problems 1 to 3. The changes are the route-length
allocation and the replacement of a member that is not getting there (under
"The strategies"), the stricter referee, `near3` in the league, and the hard
rules (under "The rules"). Rows for everything below are in
`newton_track/results/fleet_game_v2_from800.json`.

**The fault the evaluator traced**, before → after, one round each (n = 1,
illustrations only):

| Level | Before | After |
|---|---|---|
| 599 | 200 points: a robot stuck 139.6 s, the third victim lost | 404: all out, the third at 75.0 s. The route-length allocation never picked that robot |
| 592 | 408: beacon 2 out at 71.5 s | 426: out at 52.6 s. When a robot hit ice the split was redone at once |

**Levels 800-819, twenty rounds per row.** The builder froze the code and
scored these once. While it worked, the fleet's mapped-ice change ("Walking
back onto mapped ice" in FLEET.md) was merged underneath it. The game is built
on that fleet code, so the same levels were replayed on the merged code. The
replay is the current code. It is not a fresh score: these levels had been
looked at.

| Strategy | Classic, as scored | Classic, merged | Hard, as scored | Hard, merged |
|---|---|---|---|---|
| team | 420.2 | 414.1 | 213.4 | 220.6 |
| near3 | 416.1 | 397.1 | 209.6 | 216.9 |
| swarm | 401.6 | 399.2 | 145.3 | 138.5 |
| team as first built | 417.1 | 412.6 | | |
| team, 5 m radio | | | 178.4 | 181.0 |

| Paired on the same levels | As scored | Merged |
|---|---|---|
| Classic: team against near3 | 10 / 0 / 10, p = 0.002, +4.0 | 9 / 2 / 9, p = 0.065, +16.9 |
| Classic: team against swarm | 19 / 1, p = 0.00004 | 17 / 3, p = 0.003 |
| Classic: team against team as first built | 8 / 7 / 5, p = 1.0 | 5 / 9 / 6, p = 0.42 |
| Hard: team against near3 | 9 / 2 / 9, p = 0.065, +3.8 | 10 / 4 / 6, p = 0.18, +3.6 |
| Hard: team against swarm | 19 / 1, p = 0.00004, +68.1 | 20 / 0, +82.0 |
| Hard: team clean against a 5 m radio | 16 / 4, p = 0.012, +35.0 | 20 / 0, +39.5 |

Higher / lower / tie, sign test, mean difference in points.

What holds on both:

- **The hard score sees disagreement.** A 5 m radio, on which the robots
  disagree on who digs about 70 % of the time, costs the team 35 to 40
  points. Classic scoring saw nothing (the evaluation above). Under the hard
  rules a swarm also leaves victims buried: 69 of 80 rescued, against 80 of
  80 for team.
- **Only three go** still beats everyone going: team and near3 both beat
  swarm under both rule sets.

What does not hold:

- **"team beats near3 under classic rules"** was significant as scored
  (p = 0.002) and is not on the merged code (p = 0.065). Of the merged
  +16.9, one level gives 14.5: on level 810 near3 lost two robots and a
  victim. Without it the gap is 2.5 points. **The allocation rule is still not shown to matter** under
  either rule set.
- **The new team is not separable from the team as first built** on score,
  on either code.

What the fleet's mapped-ice change did to the game:

- **Walk-ons to ice already on the robot's own map fell in every cell**: 83
  → 42 summed over the eight cells. No score moved significantly.
- **It added robot-to-robot contact near the beacons**: levels 800, 804 and
  819 went from no contact to 18 to 26 s in team, near3 and team as first
  built, the same levels in all three. The wider hazards close a route and
  helpers share waypoints round the dig, as on fleet seed 414. On level 800
  the second rescue came at 71.6 s instead of 44.8 s. **Open.**
- **Point-robot round 503** in the tests (a frozen digger): the rescues came
  at 74.5 and 89.1 s instead of 68.6 and 83.3 s.

Levels 820-839, the reserve, have not been used.

## Running it

`npy` is `~/projects/newton-sandbox/.venv/bin/python`. A six-robot round takes
two to three minutes on a laptop CPU.

```bash
npy newton_track/fleet_game.py --seeds 20 --seed-start 540          # the league: team, near3, swarm, solo
npy newton_track/fleet_game.py --seeds 5 --seed-start 500 --mode team --robots 4
npy newton_track/fleet_game.py --rules hard --mode team --radio-range 5   # the hard rules on a radio that reaches 5 m
npy newton_track/fleet_game.py --flush --sweep-speed 0.35 --mode team   # ice level with the snow, at its safe speed
npy newton_track/plot_game.py --seed 540 --mode team                # the picture above, no display needed
npy newton_track/fleet_game.py --film 540 --out demo/game_540.mp4   # 3D clip, needs a display
npy newton_track/test_fleet_game.py                                 # 239 rule checks, no physics, about a minute
```

| File | What it is |
|---|---|
| `newton_track/fleet_game.py` | The game: levels, the multi-beacon transceiver, the referee, the agent (`GameAgent`, a subclass of the fleet's `RobotAgent`), the three strategies, the league table. |
| `newton_track/test_fleet_game.py` | Scoring, beacon placement, the transceiver, the allocation rule on hand-built tables, and whole rounds on point robots checking that every robot computes the same allocation on every tick. |
| `newton_track/plot_game.py` | Plays one round and draws it from above. |

## Known faults

- **Helpers touch near the beacon since the two-disc hazards** (levels 800,
  804, 819; see Version 2).
- **A robot can stand 28 s within 2.45 m of its beacon without arriving**
  (level 811, classic, in both the new and the old `team`). Unexplained, and
  the no-progress rule did not catch it.
- **Robots walk onto ice already on their own map**: levels 592, 703 and 819
  among the traced ones. This is the fleet's planner; FLEET.md, "Walking back
  onto mapped ice", has the change made there.
- **Two helpers released from one dig walk abreast to the next and rub
  shoulders**, 0.35 to 0.4 m apart. The give-way rule only looks ahead. Nobody
  fell from it.
- **Every robot the team lost went down on ice in the slip reflex's own
  failure modes** (16 of 16 across the evaluator's team rounds). Walking
  between digs meets ice at an angle more often than the sweep does: 11 of
  the 16 were on their way to a dig. In swarm and solo rounds robots also
  fall off the ice, pushing each other.
- **A sweeper boxed in by overlapping keep-out zones can walk back down the
  field** (level 505, about 30 s of wandering).

## What is NOT claimed

- **That the allocation rule is what wins.** Not under either rule set on the
  current code (Version 2).
- **That the classic score measures coordination.** It does not; the hard
  score responds to a radio on which the robots disagree (Version 2). Whether
  it responds to other kinds of coordination failure was not tested.
- **The builder's table is from mission code at commit ed9062e.** The
  evaluator replayed its levels on the current code and got the same means to
  within 3 points; the evaluator's own table is on the current code.
- **Several parts of the allocation rule are not shown to matter**: the 1 m
  stickiness margin, waiting at the next beacon, and the best split against
  "the older beacon takes its three nearest" made no measurable difference.
- **The 3D clip has never been rendered.** The film hook is written and has
  not produced a frame; the machine it was built on had no display.
- **One field size, one victim count, one clock.**

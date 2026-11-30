# Fleet track

A team of Unitree G1s runs an avalanche search across a snowfield with hidden
ice. Built on the Newton track (read `NEWTON_TRACK.md` first for the engine, the
policy and the friction results this depends on). Added 2026-11-26/27. Code is in
`newton_track/fleet_*.py`.

**There is also a game built on this fleet**: six robots, three buried
beacons, a clock and a score. See [GAME.md](GAME.md).

## The task

Someone is buried in a 12 x 14 m debris field with a transceiver beacon. Four
robots line up along the bottom edge and must:

1. sweep the field so no strip is left unsearched (transceiver range 2 m);
2. pinpoint the beacon once any of them picks up its signal;
3. assemble a dig team of three at the burial point.

Three patches of ice lie under the snow, about 5 % of the field, and nobody can
see them. This policy cannot walk on ice: the single-robot sweep puts its limit
at friction 0.15 to 0.2, the snow here is 0.4 and the ice 0.08.

![One mission, seed 25, reflex and radio on](demo/newton_fleet_reflex_contact_sheet.png)

One mission, seed 25, a frame every ten seconds. At 10 s the second robot from
the left feels ice and backs off (cyan), and the patch it reported gets an
orange keep-out ring that the others walk round. At 46.1 s the beacon is
pinpointed and three robots close in on it. This is one seed and an
illustration, not a measurement; the results are in the tables below.

## How the team is built

**Each robot is its own agent.** It knows its own pose, its own transceiver
reading and what arrived in its inbox, and it decides its own walking command.
There is no central planner. Agents agree on lanes and dig positions because
they all apply the same deterministic rule to the same shared roster.

**They share a broadcast bus** with five message types:

| message | meaning |
|---|---|
| `POSE` | heartbeat at 5 Hz: who I am, where, what I am doing, which dig slot I claim, and what I know of the team, the ice and the beacon, so news crosses more than one hop |
| `DOWN` | I fell, here |
| `HAZARD` | there is ice here |
| `SIGNAL` | my transceiver reads the beacon: estimated position and range |
| `FOUND` | pinpointed: dig here |

**What coordination consists of:**

- Lanes are an equal split of the field among the robots still standing, left
  to right. When one goes down the rest close up. One that falls behind keeps
  its lane and finishes it late.
- Robots sweeping level with each other stay abreast: whoever is ahead slows
  down. Nobody waits for a robot more than half a metre behind or one backing
  off ice ("Where the first pass loses time").
- A hazard one robot finds is routed around by all of them.
- On a signal, the robot with the shortest range pinpoints. The others each claim
  one of twelve dig slots around it and keep the claim; a taken slot blocks its
  two neighbours.

**Each robot also has a slip reflex** (`fleet_reflex.py`). It estimates how much
sideways grip the ground is giving from its own motion, confirms ice when a
planted foot slides while that grip is low, stops, backs out onto snow, and
reports the ice edge. It reads nothing about the ground. Measured alone on 128
paired encounters (seeds 300-315): 126 falls without it, 2 with it, and no alarm
in 79.6 robot-minutes on plain snow. That pools four approaches, three of them
easy. Square-on at sweep speed, the hard one, it falls 6 times in 256. See "The
reflex, looked at harder" below for what it does not handle.

**The ablation.** `--mode independent` is the same robots, sensors, controller,
reflex and ice with the bus switched off. Each robot sweeps the lane it started
in and reacts only to what it senses itself. Both modes run on the same seeds.

## Running it

`npy` is `~/projects/newton-sandbox/.venv/bin/python`, as in `NEWTON_TRACK.md`.

```bash
npy newton_track/test_fleet_route.py                       # planner geometry, 1 s
npy newton_track/fleet_sim.py                              # measured snow and ice friction
npy newton_track/fleet_reflex.py                           # reflex tables (slow)
npy newton_track/fleet_search.py --seeds 20 --seed-start 60 --reflex   # 25 min
npy newton_track/fleet_search.py --film 25 --reflex        # one mission to demo/, needs a display
npy newton_track/fleet_search.py --seeds 20 --reflex --flush --sweep-speed 0.35   # flush ice at its safe speed
npy newton_track/fleet_comms.py --help                     # radio and team-size studies (hours)
npy newton_track/report.py                                 # regenerate the tables below
```

| File | What it is |
|---|---|
| `fleet_sim.py` | N policy-driven G1s in one MuJoCo-CPU scene on snow with ice patches. About 230 control ticks per second for four robots. No decisions. |
| `g1_collision.py` | 29 collision-only primitives per robot, so a fallen robot lies on the snow. Upright walking is bit-identical with and without them. |
| `fleet_reflex.py` | The slip reflex and its own evaluation. |
| `fleet_flush.py` | Flush-ice and sweep-speed study: six cells of full missions, with controls. |
| `fleet_search.py` | The mission: agents, bus, path planner, scoring, paired evaluation. |
| `test_fleet_route.py` | Geometry cases for the planner and the dig positions, each a shape that broke an earlier version in a real mission. No simulation. |
| `fleet_comms.py` | `LossyBus` (packet loss, range limit), candidate agent variants, and the radio and team-size studies. |
| `film_fleet.py` | Wide-shot renderer: snow, footprints, the beacon, mapped hazards, radio links, role markers. Rendering only. |

## Results

Scoring. **Located**: a robot declared the burial point within 1 m of the truth.
**Assembled**: three robots standing, holding, within 1.7 m of the true beacon
for a full second. Three is fixed, so a team that has lost two of four cannot
assemble. A mission has 100 simulated seconds.

Which seeds count. Every table below was rerun on the code as it stands at
commit 2d2d762 (relaying, the second pass, the reworked reflex, the far-end lane
rule, the dig-phase fixes, and a sweep that no longer waits for robots behind),
320 missions. Seeds 200-219 were fresh when they were first scored, on commit
37d659f, and have been used since as a regression set, as have 20-39. So no row
here is a first look. For numbers on seeds nobody had used, read the sections
further down: each change was scored once on its own fresh set. The planner was
debugged on seeds 0-39.

<!-- BEGIN GENERATED (newton_track/report.py, fleet section) -->

### Fleet search, seeds 200-219 (fresh when first scored, on commit 37d659f; a regression set since)

4 robots, snow mu 0.4, ice mu 0.08, three ice patches. Every row is the same seeds.

| slip reflex | radio | beacon located | dig team assembled | robots lost per mission | median s to locate | median s to assemble |
|---|---|---|---|---|---|---|
| off | on | 20/20 | 13/20 | 1.25 | 25.3 | 30.4 |
| off | off | 17/20 | 0/20 | 1.30 | 24.2 | - |
| on | on | 20/20 | 20/20 | 0.10 | 25.7 | 32.5 |
| on | off | 20/20 | 0/20 | 0.10 | 25.6 | - |

- Reflex off, radio on, did not assemble: seed 206 (lost 2), seed 209 (lost 2), seed 211 (lost 3), seed 212 (lost 2), seed 214 (lost 2), seed 217 (lost 2), seed 218 (lost 2).

### Fleet search, seeds 60-79 (held out while the planner was written; a regression set since)

4 robots, snow mu 0.4, ice mu 0.08, three ice patches. Every row is the same seeds.

| slip reflex | radio | beacon located | dig team assembled | robots lost per mission | median s to locate | median s to assemble |
|---|---|---|---|---|---|---|
| off | on | 20/20 | 10/20 | 1.55 | 25.8 | 29.4 |
| off | off | 18/20 | 0/20 | 1.55 | 24.9 | - |
| on | on | 20/20 | 20/20 | 0.20 | 26.0 | 36.8 |
| on | off | 20/20 | 0/20 | 0.20 | 25.7 | - |

- Reflex off, radio on, did not assemble: seed 62 (lost 3), seed 64 (lost 2), seed 66 (lost 2), seed 68 (lost 3), seed 72 (lost 2), seed 74 (lost 2), seed 75 (lost 3), seed 76 (lost 2), seed 77 (lost 2), seed 78 (lost 2).

### Fleet search, seeds 0-19 (used to debug the planner)

4 robots, snow mu 0.4, ice mu 0.08, three ice patches. Every row is the same seeds.

| slip reflex | radio | beacon located | dig team assembled | robots lost per mission | median s to locate | median s to assemble |
|---|---|---|---|---|---|---|
| off | on | 20/20 | 11/20 | 1.25 | 28.8 | 31.8 |
| off | off | 15/20 | 0/20 | 1.50 | 27.5 | - |
| on | on | 20/20 | 20/20 | 0.00 | 29.5 | 42.8 |
| on | off | 20/20 | 0/20 | 0.05 | 29.4 | - |

- Reflex off, radio on, did not assemble: seed 1 (lost 2), seed 6 (lost 2), seed 9 (lost 2), seed 10 (lost 2), seed 11 (lost 2), seed 13 (lost 2), seed 14 (lost 2), seed 15 (lost 2), seed 16 (lost 2).

### Fleet search, seeds 20-39 (used to debug the planner)

4 robots, snow mu 0.4, ice mu 0.08, three ice patches. Every row is the same seeds.

| slip reflex | radio | beacon located | dig team assembled | robots lost per mission | median s to locate | median s to assemble |
|---|---|---|---|---|---|---|
| off | on | 20/20 | 9/20 | 1.60 | 29.4 | 33.9 |
| off | off | 14/20 | 0/20 | 1.50 | 25.6 | - |
| on | on | 20/20 | 20/20 | 0.05 | 30.9 | 43.7 |
| on | off | 20/20 | 0/20 | 0.15 | 30.3 | - |

- Reflex off, radio on, did not assemble: seed 20 (lost 2), seed 21 (lost 2), seed 22 (lost 2), seed 23 (lost 2), seed 25 (lost 3), seed 28 (lost 2), seed 30 (lost 3), seed 31 (lost 2), seed 32 (lost 2), seed 33 (lost 2), seed 37 (lost 3).

<!-- END GENERATED -->

### Reading the numbers

- **With the reflex and the radio, the team did the whole job in all 80
  missions**, losing 7 robots. The slowest dig team stood at 76.8 s of 100.
- **The sweep change bought time on almost every seed.** Against the previous
  tables (commit 37d659f), reflex and radio on, same 80 seeds: located sooner
  on 75 of 80 (median 5.8 s), assembled sooner on 71 of 80 (median 3.6 s).
- **Robots lost went from 4 to 7 in 80 missions**: more on 6 seeds, fewer on 3
  (sign test p = 0.51). Not distinguishable from chance here, but it is the
  direction the sweep change's own fresh seeds showed, and the mechanism is
  plausible: every ice encounter is now at full pace.
- **The reflex is what makes the task possible.** Without it the team loses 1.4
  robots a mission (113 in 80) and assembles 43 times in 80. Every one of the
  37 failures had lost two or more robots, and three are needed to dig.
  Coordination does not protect against ice on its own (113 lost with the
  radio, 117 without): a team with no reflex learns about a patch by losing a
  robot to it.
- **"Assembled 0/20 with the radio off" is true almost by construction, and
  should not be quoted as the size of the coordination effect.** Without a radio
  a robot only walks to the beacon if its own transceiver hears it. The range is
  2 m and the lanes are 3 m apart, so three robots gathering needs luck the
  layout does not offer (it happened in none of 160 missions). The row shows
  that the task needs communication. It does not measure how good the
  coordination is.
- **"Located" is the comparison a lone robot can win**, and with the reflex on
  it is 20/20 either way on every set. Without the reflex the radio is worth
  16 beacons in 80 (80 located against 64): when a robot falls, the line closes
  up over its lane, and what it still misses the second pass goes back for.
- **Coordination no longer costs time to locate.** With the reflex on, the
  median time to locate is 25.7 s with the radio and 25.6 s without on seeds
  200-219. It used to be 31 s against 26 s, when the line waited for its
  slowest member.
- **Seeds 30 and 214, the old near misses, now have margin.** Seed 30 was once
  the reflex-on mission that never found the beacon, and seed 214 assembled at
  97.1 s when the second pass was first merged. Neither is among the missions
  over 70 s now; the only one is seed 65, at 76.8 s.

## What an independent evaluation found

An agent that built none of this was given the repository at commit 7de6f3d
and asked to find what is wrong, not to confirm. It audited the code and the
write-up, then scored the fleet on seeds 600-659, which nobody had used. That
commit is from just before the sweep stopped waiting for robots behind. Rows
are in `results/fleet_eval.json`.

**The audit.**

- **No agent reads ground truth.** Every input to `RobotAgent` was traced. The
  agent code has no reference to the scenario, the simulator, the beacon, the
  patches or the score, and the reflex reads body states only.
- **The scoring computes what this file says**, and is not lenient in
  practice: the third-closest member of every dig team was within 1.41 m of
  the true beacon, and no mission was "assembled" without being "located".
- **Runs are deterministic.** The same seed twice gives identical rows.
- **Every number it recomputed from a committed raw file matched**, across all
  sections, p-values included.
- **About fourteen claims had no raw file in the repo.** Those rows have since
  been added under `results/raw/`.

**Fresh score, seeds 600-639, forty missions per row**, 95 % intervals in
brackets:

| Setup | Located | Assembled | Robots lost in 40 | Median s to locate | Median s to assemble | Slowest s |
|---|---|---|---|---|---|---|
| reflex on, radio on | 40/40 [91-100 %] | 40/40 [91-100 %] | 1 | 34.7 | 44.3 [35.8, 50.8] | 83.0 |
| reflex on, radio off | 40/40 | 0/40 | 3 | 26.2 | - | - |
| reflex off, radio on | 40/40 | 22/40 [40-69 %] | 50 | 27.3 | 31.2 | 46.6 |
| reflex off, radio off | 35/40 [74-95 %] | 0/40 | 57 | 24.3 | - | - |
| flush ice at 0.35 m/s, reflex and radio on | 40/40 | 40/40 [91-100 %] | 3 | 45.5 | 64.0 [51.0, 72.0] | 90.6 |

- **The headline holds on seeds nobody had used**: 40 of 40 with reflex and
  radio, one robot lost.
- **The reflex effect holds**: 18 dig teams gained and none lost with it
  (p = 0.000008), and 1 robot lost against 50.
- **The realistic setup holds**: 40 of 40, a median 15.7 s later than the
  default, slower on 39 of 40.
- **"Median 37 s to assemble" was the fastest of four sets.** The evaluator
  measured 44.3 s.

**The same forty seeds on the current code** (commit 2d2d762 onward: the sweep
no longer waits for robots behind). Run by the orchestrator after the
evaluation, so these seeds had been seen once; nothing was changed in
between. Rows are in `results/fleet_eval_current_default_600.json` and
`results/fleet_eval_current_realistic_600.json`. Paired against the
evaluator's run on the same seeds:

| Setup | Assembled | Robots lost in 40 | Median s to locate | Median s to assemble | Slowest s |
|---|---|---|---|---|---|
| default, evaluator's code | 40/40 | 1 | 34.7 | 44.3 | 83.0 |
| default, current code | 40/40 | 4 | 26.3 | 38.2 | 66.2 |
| realistic, evaluator's code | 40/40 | 3 | 45.5 | 64.0 | 90.6 |
| realistic, current code | 39/40 | 3 | 36.5 | 55.8 | 96.5 |

- **The beacon is found sooner on 79 of 80 missions** (median 6.3 s default,
  7.5 s realistic), and the dig team stands sooner on 73 of 79.
- **Robots lost on the default setup went from 1 to 4** (more on 4 seeds,
  fewer on 1, p = 0.38). Third seed set in a row pointing the same way, none
  significant alone.
- **One realistic mission now fails with nobody lost** (seed 637): the beacon
  was located at 40.6 s and no dig team formed in the 59 s left. On the older
  code it assembled at 80.8 s. Traced since: two alarms on ice the team had
  already mapped closed the short way in. The mapped-ice change assembles it at
  58.9 s ("Walking back onto mapped ice"; one mission).

**A stress test this file did not have: ice friction**, seeds 640-659, twenty
missions per row, same seeds, reflex and radio on:

| Ice friction | Assembled | Robots lost in 20 | Robots lost per reflex alarm |
|---|---|---|---|
| 0.05 | 19/20 | 6 | 6 of 39 |
| 0.08 (everything here was built at this) | 20/20 | 0 | 0 of 38 |
| 0.12 | 20/20 | 0 | 0 of 40 |

- **The results carry over to less slippery ice and not to more slippery
  ice.** At 0.05 the back-out fails about one time in seven and one mission in
  twenty lost its dig team. Against all of the evaluator's alarms at 0.08 (4
  lost in 199), 6 in 39 is p = 0.002.

**Why robots are lost.** Over its 220 reflex-on missions, 13 robots:

- 12 fell on ice during the reflex's own back-out, 1.2 to 2.9 s after the
  alarm, after walking on within 17 degrees of square-on. Nine were sweepers
  and three were helpers.
- 1 was released with an ankle still on the patch and fell 0.76 s later,
  inside the reflex's one-second unarmed window.
- None fell on plain snow, none without an alarm, and no alarm fired clear of
  the ice (0 of 353).

**The five problems it ranked highest**, with what has been done since:

1. **Nothing here holds below friction 0.08**, and this file did not show by
   how much. Now shown above. Not fixed.
2. **No table described the current code**, and seeds 200-219 were still
   labelled "held out, scored once" after being reused as a regression set and
   after one of them (214) was tuned on. The tables have since been rerun on
   the current code and relabelled.
3. **The reflex's back-out is the one unfixed failure, and the team walks back
   onto mapped ice.** 9 of 73 alarms on the default setup and 12 of 75 on the
   realistic one were on a patch the team had already reported, almost always
   the same robot coming at it from another side. The 1.3 m hazard disc is
   smaller than a 2 m patch. A quarter of alarms came from helpers crossing
   unswept ground to the dig. Mapped-ice alarms are now down by about two
   thirds; robots lost are not ("Walking back onto mapped ice"). The back-out
   is still open.
4. **Missing raw data.** Added under `results/raw/`.
5. **Sweep holes plus a thin clock.** The second pass rescued 1 of 40 default
   missions and 1 of 40 realistic ones, the latter at 90.6 s of 100. Fresh
   evidence for the second pass with the reflex on is three missions in all.

Smaller points it raised, now listed under "What is NOT claimed": the robots
have perfect knowledge of their own position, robots lost are only counted
until a mission ends, and medians are over successes.

Discrepancies it found between this file and the raw files: "79.6
robot-minutes of plain snow with no alarm" is from a run whose rows were not
kept, and the committed file holds 40.0 robot-minutes; "released on the ice:
16" has 15 in the committed summary.

## How much radio, and how many robots

Two studies (`fleet_comms.py`). `LossyBus` drops each message to each receiver
independently with probability p, or delivers only within a range. They have
been run twice, and the tables below show both:

- **Seeds 460-479, commit ed9062e, twenty missions per cell, 260 missions.**
  This is the run to read. The seeds were fresh and nothing was tuned on them.
  It is from just before the change in "Where the first pass loses time".
- **Seeds 40-51, commit 928f08f, twelve per cell.** The first run, on the code
  as it was before relaying, the longer roster memory, the second pass and the
  far-end lane rule. Kept because the fixes were found with it.

<!-- BEGIN GENERATED (newton_track/report.py, studies section) -->

### Radio study (4 robots, slip reflex on, seeds 460-479, commit ed9062e)

Medians are over the missions that assembled.

| cell | located | assembled | robots lost per mission | median s to assemble | sweep time in the wrong lane |
|---|---|---|---|---|---|
| loss 0 | 20/20 | 20/20 | 0.05 | 47.9 | 0 % |
| loss 0.5 | 20/20 | 20/20 | 0.05 | 49.2 | 0 % |
| loss 0.8 | 20/20 | 20/20 | 0.15 | 50.5 | 2 % |
| loss 0.95 | 20/20 | 20/20 | 0.05 | 43.2 | 23 % |
| range 5 m | 20/20 | 20/20 | 0.00 | 47.9 | 1 % |
| range 3 m | 20/20 | 19/20 | 0.10 | 47.7 | 33 % |
| independent | 20/20 | 0/20 | 0.15 | - | - |

### Team size (seeds 460-479, commit ed9062e)

| cell | located | assembled | robots lost per mission | median s to assemble | robot-metres walked |
|---|---|---|---|---|---|
| n=3 coordinated | 20/20 | 19/20 | 0.05 | 54.5 | 44 |
| n=4 coordinated | 20/20 | 20/20 | 0.05 | 47.9 | 54 |
| n=5 coordinated | 20/20 | 20/20 | 0.15 | 43.4 | 62 |
| n=6 coordinated | 20/20 | 20/20 | 0.15 | 42.0 | 72 |
| n=4 coordinated, no reflex | 20/20 | 12/20 | 1.30 | 34.4 | 42 |
| n=6 coordinated, no reflex | 20/20 | 18/20 | 1.70 | 31.7 | 61 |
| n=4 independent | 20/20 | 0/20 | 0.15 | - | 60 |

### Radio study (4 robots, slip reflex on, seeds 40-51, commit 928f08f)

Medians are over the missions that assembled.

| cell | located | assembled | robots lost per mission | median s to assemble | sweep time in the wrong lane |
|---|---|---|---|---|---|
| loss 0 | 12/12 | 11/12 | 0.33 | 25.5 | 0 % |
| loss 0.5 | 12/12 | 12/12 | 0.17 | 27.0 | 2 % |
| loss 0.8 | 12/12 | 11/12 | 0.25 | 28.2 | 47 % |
| loss 0.95 | 8/12 | 8/12 | 0.08 | 31.4 | 88 % |
| range 5 m | 12/12 | 12/12 | 0.00 | 25.3 | 59 % |
| range 3 m | 12/12 | 5/12 | 0.17 | 21.2 | 77 % |
| independent | 12/12 | 0/12 | 0.08 | - | - |

Candidate agent changes, same seeds and radio:

| cell | located | assembled | robots lost per mission | median s to assemble | sweep time in the wrong lane |
|---|---|---|---|---|---|
| loss 0.8 +memory | 12/12 | 12/12 | 0.08 | 28.3 | 5 % |
| loss 0.8 +patient | 12/12 | 12/12 | 0.00 | 28.4 | 5 % |
| range 5 m +relay | 12/12 | 12/12 | 0.08 | 26.4 | 2 % |
| loss 0.95 +memory | 12/12 | 11/12 | 0.33 | 30.4 | 44 % |
| loss 0.95 +patient | 12/12 | 12/12 | 0.33 | 29.5 | 40 % |
| range 3 m +relay | 12/12 | 11/12 | 0.00 | 26.4 | 25 % |
| loss 0 +relay | 12/12 | 11/12 | 0.33 | 25.5 | 0 % |
| loss 0.95 +steady | 12/12 | 12/12 | 0.08 | 29.2 | 16 % |
| loss 0.8 +steady | 12/12 | 12/12 | 0.08 | 28.2 | 2 % |
| loss 0 +steady | 12/12 | 12/12 | 0.00 | 25.9 | 0 % |

### Team size (seeds 40-51, commit 928f08f)

| cell | located | assembled | robots lost per mission | median s to assemble | robot-metres walked |
|---|---|---|---|---|---|
| n=3 coordinated | 12/12 | 11/12 | 0.08 | 41.3 | 37 |
| n=4 coordinated | 12/12 | 11/12 | 0.33 | 25.5 | 41 |
| n=5 coordinated | 12/12 | 12/12 | 0.00 | 23.9 | 53 |
| n=6 coordinated | 12/12 | 12/12 | 0.17 | 24.8 | 62 |
| n=4 coordinated, no reflex | 12/12 | 9/12 | 0.83 | 25.2 | 38 |
| n=6 coordinated, no reflex | 12/12 | 12/12 | 1.08 | 24.8 | 56 |
| n=3 independent | 12/12 | 0/12 | 0.17 | - | 42 |
| n=5 independent | 12/12 | 0/12 | 0.00 | - | 74 |
| n=6 independent | 12/12 | 1/12 | 0.00 | 46.0 | 90 |
| n=4 independent | 12/12 | 0/12 | 0.08 | - | 62 |

<!-- END GENERATED -->

**What the current code does (seeds 460-479).** Comparisons are paired on the
same seeds.

- **A bad radio no longer breaks the team.** 20/20 assembled at every loss rate
  up to 95 %, and 19/20 on a 3 m radio. On the first run 95 % loss found the
  beacon 8 times in 12 and a 3 m radio assembled 5 in 12.
- **That is the code, not the seeds.** The six coordinated radio cells were
  also rerun on the old seeds 40-51: the 3 m radio goes 5/12 to 12/12 (7 gained,
  none lost, p = 0.016) and 95 % loss 8/12 to 12/12 (p = 0.125).
- **80 % loss costs time, not missions**: 2.4 s later at the median, slower on
  16 of 20 seeds (p = 0.012).
- **95 % loss is faster than 80 %**, on 16 of 20 seeds, median 4.5 s
  (p = 0.012). The likely reason, not tested: with so few fresh positions to
  pace against, robots stop waiting for each other. The radio-off team hears
  its first signal 8.7 s sooner than the clean-radio team on 20 of 20.
- **A 5 m radio cannot be told from a clean one.**
- **A 3 m radio costs one mission in twenty** (seed 476; p = 1.0). A robot fell
  in the reflex back-out, and a second, out of earshot at the far end, went on
  a second pass away from the beacon and heard the news at 97.9 s.
- **Robots still walk in the wrong lane on the worst radios**: 23 % of sweep
  time at 95 % loss and 33 % at 3 m, down from 88 % and 77 %.
- **Dig-position conflicts** over 1 s: 3 of 20 missions at 80 % loss, 15 of 20
  at 95 %, 2 of 20 at 3 m. None ended with two robots parked on one position
  and no dig team was lost to one.
- **More robots are faster, not more reliable.** Against four: three are 6.5 s
  slower (15 of 19, p = 0.019), five 3.1 s faster (15 of 20, p = 0.041), six
  5.0 s faster (18 of 20, p < 0.001). The gain is after the beacon is located:
  8.1, 4.9 and 3.5 s from located to assembled for four, five and six.
- **Spare robots do not change how many are lost**: 1, 3 and 3 in twenty
  missions for four, five and six (p = 0.63).
- **The reflex is what matters at four robots.** Without it four lose 8 dig
  teams in 20 and gain none (p = 0.008), and 26 robots against 1.
- **The time and distance columns differ between the two runs because the
  seeds differ.** On seeds 40-51 the current code assembles at a median 26.0 s
  against 25.5 s then. The fresh seeds have later finds.
- **Every failure, by cause**: no failure was dig-position trouble and none was
  an unlocated beacon. Three robots, seed 471: one fell at 12 s and there is no
  spare. Six robots without the reflex, two seeds: four of six lost on ice.
  Four without the reflex, eight seeds: two or three lost.
- **The "wrong lane" measure was itself wrong** once any robot had parked at
  the far end, and is fixed: on a clean radio with the beacon out of reach it
  read 3.25 % where the truth is 0.26 % (twelve missions). On ordinary missions
  the two read the same.
- **Three study variants had drifted** from the agent they modify and were
  repaired (`+memory`, `+steady`, a name clash in `+patient`). `+relay` is
  superseded by the agent's own relaying and now measures a fault of its own;
  its docstring says so. The candidate table was not rerun.

Faults in the mission code seen during this run, one mission each, **not
fixed**:

- A helper that parks and then becomes the pinpointing robot 0.14 s later
  keeps a stale "holding" flag and stops 0.6 m from the burial point instead
  of 0.5 (six robots, seed 478).
- The pinpointing role flaps between two robots both in range: six flips in
  3.5 s (six robots, seed 468).
- A lower-numbered robot can tailgate a higher-numbered one, since robots
  only give way to lower numbers: two sweepers in file 0.34 to 0.45 m apart
  for 11.5 s (seed 476). Nobody fell.
- A helper walked 0.6 m past the far edge of the field going round mapped ice
  (80 % loss, seed 468).
- The full-ring rule for teams of five and six fired once, for 0.12 s, and was
  harmless. The case it was written for never arose, because a mission ends
  once three robots are in place.

**What the first run found (seeds 40-51, older code).**

**Radio.**

- **The team tolerates losing four packets in five.** Up to 80 % loss costs a
  few seconds and no missions. Heartbeats at 5 Hz and SIGNAL repeated every tick
  give it that margin.
- **It breaks at 95 % loss, and the cause is the teammate-timeout, not a lost
  one-shot message.** A robot that has not heard a teammate for 1.5 s treats it
  as gone. At 95 % loss that happens to live teammates 68 % of the time, a robot
  that hears nobody takes the whole field as its lane, and all four head for the
  middle: on four seeds the beacon near the field edge was never found, where
  the radio-off robots found it on all twelve. So a bad radio was worse than no
  radio. "Sweep time in the wrong lane" tracks this: 0 %, 2 %, 47 %, 88 %.
- **A dropped FOUND broke nothing.** It was missed by a teammate in almost every
  lossy mission, and SIGNAL covers for it.
- **A 3 m range fails for a different reason**: two robots out of earshot never
  hear SIGNAL or FOUND and park at the top of the field. The study put this down
  to nothing being relayed. Relaying has since been built and does not fix it
  (next section): those robots have no radio path at all.
- **Dig-slot claims do conflict under heavy loss** (two helpers claiming the same
  or neighbouring position for over a second in 7 of 12 missions at 80 % loss
  and in every mission that reached the dig at 95 %). No assembly was lost to it.
- **Smallest change that holds up: remember a silent teammate for 10 s instead
  of 1.5 s**, while still pacing only against fresh heartbeats (`+memory`). At
  95 % loss it takes located from 8/12 to 12/12. `+patient` adds repeating DOWN
  and HAZARD and is not distinguishable from it on twelve seeds. `+relay` is what
  a 3 m range needs (5/12 to 11/12) and is a bigger edit. `+steady` has the best
  lanes at 95 % but changes behaviour on a clean radio, so it was not taken.
  **The `+memory` change is now in `fleet_search.py`.** The tables above are from
  the commit before it. At commit ab9f1c3 the unmodified agent reproduced the
  `+memory` cells mission for mission at 80 % and 95 % loss (12 of 12 each), and
  all twenty clean-radio held-out missions were identical to before. The agent
  has relayed since then, so under packet loss it no longer matches those cells
  mission for mission; the totals are the same (next section). The study's
  candidate agents set `relay = False` and still measure what they measured.

**Team size.**

- **With the reflex on there is almost nothing left for spare robots to buy.**
  Four robots fail one mission in twelve here; a fifth buys it back; a sixth adds
  nothing but walking.
- **Three robots are slower, not less reliable**: 41 s to assemble against 26 s.
  With no spare, one fall ends the mission.
- **Without the reflex, spares matter**: six robots assemble 12/12 where four
  manage 9/12, at the price of more robots lost (1.08 against 0.83 a mission).
  Three discordant seeds, so suggestive only.

Found on that commit, with the seed that shows it: a pinpointing robot kept
advertising a dig slot it had claimed earlier as a helper (loss 0.95 seed 50).
It now drops the claim; that changed no outcome on the 44 missions re-run. Still
open: one residual repeat on a mapped patch that ended with two robots down
(loss 0.8 seed 49, 1 mission in 204); and every robot lost on a clean radio in
these studies went down during the reflex's own back-out, one of them more than
0.6 m outside any patch.

## Relaying, and the hole in the sweep

Two follow-ups to the studies above, each run by its own agent on a frozen copy
of commit ab9f1c3 and scored once on seeds nobody had used. Rows are in
`results/fleet_relay.json`.

**Relaying.** The 5 Hz heartbeat now also carries what its sender knows: every
teammate in its roster with the age of that entry, robots known to be down,
mapped ice, the best beacon signal, and the burial point. A receiver back-dates
each relayed position by its age, so one that crossed two robots is exactly as
old as it is and never beats a newer one heard directly, and nothing circulates
past ten seconds. A fallen robot keeps a heartbeat. `RobotAgent.relay = False`
is the agent as it was.

Four robots, reflex on, coordinated, seeds 80-99, n = 20 per cell, paired.
"Before" is ab9f1c3.

| Radio range | | Located | Assembled | Robots lost per mission | Median s to assemble | Messages per mission |
|---|---|---|---|---|---|---|
| 3 m | before | 20/20 | 15/20 | 0.35 | 31.1 | 1914 |
| 3 m | after | 19/20 | 16/20 | 0.10 | 37.0 | 1831 |
| 5 m | before | 20/20 | 20/20 | 0.10 | 41.0 | 1781 |
| 5 m | after | 20/20 | 20/20 | 0.05 | 40.8 | 1497 |
| unlimited | before | 20/20 | 20/20 | 0.05 | 42.2 | 1493 |
| unlimited | after | 20/20 | 20/20 | 0.05 | 42.2 | 1502 |

- **Relaying does not fix a 3 m radio.** Assembled 15/20 to 16/20: gained on
  seeds 87 and 89, lost on seed 80, sign test p = 1.0. Robots lost fell from 7
  to 2 over twenty missions (fewer on five seeds, more on one, p = 0.22), which
  is suggestive and no more.
- **It does deliver what the radio can carry.** At 3 m a robot without the news
  that was in radio contact with one that had it waited 4.3 s per mission
  before and 0.2 s after, and sweep time in the wrong lane fell from 81 % to
  29 %.
- **What is left has no radio path.** Lanes are 3 m apart and the radio reaches
  3 m, so the whole line is connected for only 44 % of the sweep, and time spent
  uninformed and cut off did not move (24.8 s to 23.1 s). Of the four missions
  that still fail at 3 m, two split two and two after an ice back-off and two
  robots park at the top 4.5 to 6 m from the beacon (seeds 80, 81); in one every
  robot forgets the others, takes the whole field as its lane, and a beacon near
  the left edge is never swept (seed 91); in one a helper kept a dig slot it had
  claimed from the far side and walked through the robot standing on the beacon
  (seed 93, a planner fault: `keep_out_discs` ignores a parked teammate within
  0.9 m of the target).
- **The 5/12 at 3 m in the radio study is from commit 928f08f.** After the
  roster-memory change the unmodified agent already assembled 9/12 on those
  seeds and 15/20 on these.
- **A clean radio is untouched.** On seeds 60-79 all twenty missions are
  identical before and after. The only difference is the message count on seed
  70, where the fallen robot now keeps a heartbeat.
- **Under packet loss it changes individual missions and no totals.** Seeds
  40-51, n = 12: at 80 % loss located 12/12 and assembled 12/12 before and
  after; at 95 % loss located 12/12 and assembled 11/12 before and after (seed
  40 gained, seed 46 lost), robots lost 4 before and 2 after.
- **The price is bytes, not messages.** A heartbeat grows from 86 to about 300
  to 340 bytes as JSON text, an upper bound on a packed format.
- **What got worse at 3 m**: located 20/20 to 19/20 (seed 91), three seconds
  slower to assemble on the fourteen seeds where both arms assembled, and
  dig-slot conflicts of over a second in 3 of 20 missions against none.

**The hole in the sweep.** Tracing seed 30 (above) showed the sweep can leave
ground no robot came within 2 m of, and that the team then parks.

- **Thin lines leave seams.** Three lanes on a 12 m field are 4 m apart, twice
  the transceiver range with no overlap. Two lanes are 6 m apart and x 5 to 7 is
  never searched, a fifth of where a beacon can be.
- **How often.** With the beacon moved out of reach, reflex on, 11 of 40
  layouts (seeds 20-39 and 120-139) leave some beacon-eligible ground
  unsearched: 1.0 % of it on average, 12.9 % at worst (seed 135, two robots
  down).
- **Which failures it explains.** Coordinated missions where the beacon was not
  located: seed 30 (reflex on, nobody lost), seed 79 (reflex off, two lost,
  beacon at x 5.27 between lanes 3 and 9), and seed 135 (reflex on, two lost
  during the reflex's back-out). Each parked with 27 to 60 s unused. The
  unlocated missions with the radio off are a different thing: a robot fell in
  the beacon's lane and nobody takes a lost lane.
- **A narrow fix was tried and not taken.** A straggler that follows the
  nearest seam between lanes instead of walking straight ahead fixes seed 30,
  on which it was designed, and changes no outcome on twenty fresh seeds
  (120-139: located 19/20 and assembled 19/20 before and after). Mean unsearched
  ground went from 1.19 % to 1.03 % while layouts with a hole went from 5 to 7.
- **Fixed by a second pass**, next section.

## A second pass over what the line missed

When the team reaches the far end without a beacon it now goes back for the
ground it missed, instead of parking. Built on a frozen copy of 7b7a444 and
scored on seeds nobody had used. Rows are in `results/fleet_pass2.json`.

What each robot does, from its own track and what it has heard:

- **A map.** A 0.25 m grid of ground it believes searched: squares wholly
  within range of a place it stood, or a place a standing teammate reported.
  The radius used is 1.82 m, not 2.0, so a 4 m seam does not count as searched.
- **When it starts.** Parked at the far end with no signal, it waits until
  every robot it knows of has been parked there together for 3 s. Heartbeats
  carry "parked since", so each robot can certify that for itself.
- **Where it goes.** It claims the point with the most unsearched ground in
  reach per metre walked, nearest first, and the claim rides on the heartbeat.
  Two claims on the same ground: the robot nearer its own claim keeps it, lower
  id on a tie.
- **Nothing left to claim.** It stands between the claims teammates still
  hold, so a late find has helpers close. When nobody holds a claim everyone
  holds, and the mission ends by the old rule.
- **Mapped ice** is not searched from on top: ground beside a hazard disc is
  searched from at least 1.2 m outside it.
- **Maps are shared** once a second by robots at the far end or on a second
  pass, 336 bytes, merged by OR.

One line of scoring changed: a robot parked at the far end that has not yet
ruled out going back does not count as parked for good. On a clean radio a
second pass could not start before the old code would have ended the mission.
That rule has since been relaxed ("Starting the second pass sooner").

Four robots, coordinated, seeds 140-159, n = 20 per cell, paired:

| Cell | | Located | Assembled | Robots lost in 20 | Mean duration s | Used a second pass | Missions identical |
|---|---|---|---|---|---|---|---|
| clean radio, reflex on | before | 20/20 | 20/20 | 1 | 39.8 | | |
| | after | 20/20 | 20/20 | 1 | 39.8 | 0 | 20/20 |
| clean radio, reflex off | before | 17/20 | 13/20 | 24 | 34.2 | | |
| | after | 20/20 | 13/20 | 24 | 38.6 | 3 | 17/20 |
| 3 m radio, reflex on | before | 20/20 | 19/20 | 4 | 42.2 | | |
| | after | 20/20 | 20/20 | 4 | 42.0 | 2 | 18/20 |

With the beacon moved out of reach, reflex on, same seeds: unsearched ground
0.21 % to 0.00 % on average and 3.82 % to 0.04 % at worst; 19 of 20 teams made
a second pass, the reflex fired 5 times during them and no robot was lost in
one. Those missions run 67.4 s to 77.3 s.

- **Every beacon the first pass missed is found.** The three gains with the
  reflex off (seeds 143, 151, 158) are the thin-line case: two robots down,
  survivors on lanes 3 and 9, beacon between them. None can assemble a team of
  three with two down.
- **A 3 m radio gains from it too**, because parking at the far end out of
  earshot is the same gap: 19/20 to 20/20 here.
- **Nothing that located on the first pass changed.** On the clean radio every
  such mission is identical before and after, here and on seeds 60-79 (reflex
  on, 20 of 20 identical; reflex off, 19 identical and seed 79 newly located).
- **Seeds 100-119 were scored first and are burned.** Tracing the one robot
  lost in a second pass there (seed 106) showed a fault in the rule: a robot
  told to hold where its reflex had fired walked back onto the ice. That was
  fixed, so the table above is the reserve set. For the record, the code
  before the fix on 100-119: clean radio 20/20 and 20/20 unchanged with the
  reflex on, 20/20 and 16/20 unchanged with it off, and the 3 m radio assembled
  15/20 to 20/20.
- **With the reflex and a clean radio there is no fresh-seed evidence.** No
  such mission failed in either fresh set, so nothing was there to gain; the
  case rests on seed 30 (now located at 92.2 s and assembled at 93.8 s, one
  seed, an illustration) and on the unsearched-ground measure.
- **Time is tight.** A hole far from the top found after a long first pass
  will often be located but not assembled inside 100 s.
- **A robot that never reached the far end blocked the second pass for
  everyone**, 3 of 60 layouts. Fixed by the bounded wait below.
- **Not run**: packet loss, team sizes other than four, and the radio study's
  candidate agents on top of this.

### Starting the second pass sooner

Seed 214 assembled at 97.1 s of 100 and seed 30 at 94.1 s, so an agent timed
the hand-off from first pass to second and shortened it. Rows are in
`results/fleet_pass2_latency.json`.

Where the time went, on the three clean-radio, reflex-on missions known to
need a second pass (seeds 21, 30, 214):

| Phase | Seconds |
|---|---|
| First robot parks at the far end | 63.8 to 65.8 |
| Wait for the last robot to park | 3.0, 3.5, 6.2 |
| Last arrival to first robot going back | 2.3, 2.8, 7.4 |
| Turning round | 1.7 to 2.2 |
| Walking until the first signal | 2.6, 12.3, 9.4 |
| Signal to located | 4.7 to 4.9 |
| Located to assembled | 1.3, 3.0, 5.3 |

- **The first pass is the big term.** With the reflex on it takes about 65 s
  of the 100, so the second pass has 35 s at most.
- **The "everyone parked for 3 s" rule cost more than 3 s.** A parked robot
  that drifts off the line and steps back restarts the clock: 7.4 s on seed
  214.
- **One robot could hold everyone.** With the beacon out of reach (seeds
  140-159) the last robot parked a median 2.7 s after the first, but 32 to 42 s
  after on three layouts, which ran out the clock.

Three changes:

1. A teammate's first pass is over once it has been heard parked at the far
   end. The second pass starts when the last robot arrives, with no 3 s rule.
2. A robot that has stood at the far end for 6 s goes back whoever is missing,
   and so does any robot that hears a teammate on its second pass. The late
   robot finishes its own first pass and joins.
3. The heartbeat carries the claim decided on that tick, not the one before. A
   stale claim had let two robots each give way to the other (19 s lost on
   seed 158).

Fresh seeds 340-359, n = 20 per cell, before and after on the same seeds,
scored once. "Identical" means the same hash over every robot's pose at every
tick.

| Cell | Located | Assembled | Robots lost | Used a second pass | Identical |
|---|---|---|---|---|---|
| reflex on, clean radio | 20 to 20 | 20 to 20 | 0 to 0 | 0 | 20/20 |
| reflex off, clean radio | 20 to 20 | 14 to 14 | 20 to 20 | 0 | 20/20 |
| reflex on, 3 m radio | 20 to 20 | 20 to 20 | 0 to 0 | 5 | 15/20 |
| beacon out of reach, reflex on | - | - | 2 to 1 | 20 | 0/20 |

- **No outcome changed on fresh seeds**, because no fresh clean-radio mission
  needed a second pass. The gain there rests on seeds the agent tuned on.
- **With the beacon out of reach the second pass starts sooner in 19 of 19**
  layouts where both versions start one: median 3.0 s, mean 7.2 s, most 27.4 s.
  One layout that was blocked for the whole mission (seed 342) now starts at
  61.8 s. Missions end at 74.1 s on average, from 78.7 s.
- **Checked on the merged code against the main tables**: on seeds 200-219 and
  20-39, reflex and radio on, 37 of 40 missions are identical and the other
  three are the second-pass ones. Seed 214 assembles at 90.7 s (was 97.1), seed
  21 at 82.2 s (was 82.9), seed 30 at 93.7 s (was 94.1). The tables under
  "Results" were not regenerated for this; those three rows are a few seconds
  late in them.
- **Seed 30 is still close to the limit.** The 2.3 s gained on locating was
  lost again while the helpers converged.
- **What got worse**: turning round starts about 0.5 s slower. On seed 356,
  beacon out of reach, a late robot met a second-pass robot in its lane, then
  ice, and had not parked by 100 s (it parked at 89.0 s before). On seed 143
  with the reflex off, a tuning seed, three robots were lost where two were.
- **One case can now differ on the first pass**: a robot that finds the beacon
  more than 6 s after the first robot parked. It did not happen in the 60
  fresh beacon-in-reach missions.
- **Left alone, outside the agent's part of the code**: the first pass itself,
  and the lane split at the far end, which pulls the last robot sideways along
  the line and is the cause of most of the waiting. The lane split is fixed in
  the next section.

### The lane split at the far end

The field is split into lanes among the robots still sweeping. Parking at the
far end dropped a robot from that split exactly as a fall does, so each arrival
re-split the field among the robots still walking, and the last one up was
handed the middle of the field. Rows are in `results/fleet_farend.json`.

Measured first, beacon out of reach, reflex on, 21 layouts (seeds 140-159 and
214):

- **77 lane changes in 21 of 21 layouts**, median jump 1.5 m, largest 3.0 m.
- **It flickers.** A parked robot that drifts off the line counts as sweeping
  again and rejoins the split, so the late robot's lane flips back and forth.
- **Seed 141**: the last robot's lane went from x 10.5 to 6.0 within 0.06 s and
  flipped six more times. It took 11.2 s over a 1.4 s walk and parked 2.2 m
  sideways. **Seed 158**: a straggler walked 12.3 m and took 33.7 s where 9.5 s
  would do.
- **The mirror cases are fine.** When the beacon is heard, everyone hears it on
  the same tick and no lane changes (0 in 28 missions). Closing up over a
  fallen robot's lane was tested by removing it, 40 reflex-off missions:
  assembled 27 to 28 (p = 1.0), robots lost 48 to 46 (p = 0.79), and the beacon
  was found only on a second pass in 6 missions instead of 1. Not shown
  harmful, so it stays.

The change: a robot whose first pass is over keeps its lane in the split, at
the x where it was first heard at the far end. It no longer counts toward the
front of the line or the pacing.

Fresh seeds 360-379, n = 20 per cell, before and after on the same seeds,
scored once:

| Cell | Located | Assembled | Robots lost | Identical tick for tick |
|---|---|---|---|---|
| reflex on, clean radio | 20 to 20 | 20 to 20 | 0 to 0 | 20/20 |
| reflex off, clean radio | 20 to 20 | 10 to 10 | 28 to 28 | 20/20 |
| beacon out of reach, reflex on | - | - | 1 to 1 | 3/20 |

With the beacon out of reach:

| Measure | Before | After | Paired, n = 20 |
|---|---|---|---|
| Last robot parks after the first, median s | 3.27 | 1.01 | shorter 17, same 3, longer 0; sign test p = 0.00002 |
| Same, mean s | 6.50 | 4.10 | |
| Same, max s | 27.0 | 20.5 | |
| Second pass starts, mean s | 57.05 | 56.04 | earlier 10, same 9, later 1; p = 0.012 |
| Mission ends, mean s | 74.07 | 71.64 | shorter 13, longer 3, same 4; p = 0.021 |
| Ground never searched, m2 | 0 | 0 | |

- **The last robot now walks straight up its own lane.** It parks sooner on 17
  of 20 fresh layouts and later on none.
- **No ordinary fresh mission changed**, tick for tick. The rule acts only
  once a robot has been heard at the far end, and no fresh mission with the
  beacon in reach got that far. So there is no fresh evidence of a gain on
  ordinary missions.
- **The ordinary-mission gain rests on three seeds that were tuned on**, the
  ones known to need a second pass. On the merged code, against the commit
  before it: seed 30 assembles at 87.6 s (was 93.7), seed 21 at 79.1 s (was
  82.3), seed 214 at 89.2 s (was 90.7). The other 37 of the 40 missions on
  seeds 200-219 and 20-39 are unchanged. Since the second pass was first
  merged, seed 214 has gone from 97.1 s to 89.2 s and seed 30 from 94.1 s to
  87.6 s.
- **What got worse**: three of the 20 beacon-out-of-reach missions end 0.7 to
  1.2 s later. A late robot that detours round ice past a parked neighbour can
  inherit that neighbour's lane and park 0.14 m from it (seed 364); closest
  approach to a standing teammate was 0.55 m, no contact.
- **Long waits remain when the late robot is working round ice**: 17 to 20 s on
  three fresh layouts. The 6 s bounded wait covers the team for those.
- **A revision was tried after the score and rejected**: pinning the finished
  robot's lane was slower on all 4 layouts where it differed, by 3.6 to 10.9 s.
  The merged code is the version that was scored. Seeds 360-379 are used up.
- **Not updated**: the radio study's "sweep time in the wrong lane" measure
  (`fleet_comms.Probe._ideal_lane`) still splits among sweepers only, so it is
  wrong once any robot has parked at the far end.


## The reflex, looked at harder

A third follow-up, same method: frozen copy of ab9f1c3, tuned on harness seeds
10-25, scored on seeds nobody had used. Rows are in
`results/fleet_reflex_study.json`.

**Every robot lost with the reflex on was lost by the reflex.** Sixteen robots
were lost in 15 of the 120 committed reflex-on missions. Replayed, all 15 came
out bit-identical, and the losses sort like this:

| What the robot was doing when it went down | Lost |
|---|---|
| Reflex never fired | 0 |
| Fired too late, pelvis already on the ice | 0 |
| During the 0.3 s stop | 0 |
| In the back-out, never having left the ice | 14 |
| Released with a foot still on the ice, slid on, fell in a second back-out | 2 |
| Walked back onto a patch it had left | 0 |

- **The fourteen** met the ice square-on at sweep speed. The alarm comes with
  the pelvis 2 to 11 cm short of the edge, but this policy needs about 0.5 s
  and 9 cm to stop, so both soles end up on the ice and the backward command
  started while the robot was still sliding forward.
- **The two** were walking along a patch edge with only the left foot on it.
  The policy yaws clockwise when it backs, which with ice on the left curves
  it into the patch.
- **The published "1 fall in 128" flattered the reflex.** It pools four
  approaches and three almost never fail. Square-on at 0.5 m/s alone, the old
  reflex fell 24 and 25 times in 256 on two fresh seed sets, about one in ten.

**The change** is two defaults in `IceReflex`: pause 0.9 s instead of 0.3 s
before backing, so the slide has ended, and step right at 0.15 m/s while
backing when the foot that slid is the left one. Ice friction 0.08, raised
patch, harness seeds 300 and up:

| Test | n | Falls before | Falls after |
|---|---|---|---|
| Square-on at 0.5 m/s (seeds 300-331) | 256 | 24 | 6 |
| The four published approaches (seeds 300-315) | 128 | 3 | 2 |
| Along the edge, left foot on ice: released on the ice | 64 | 16 | 2 |
| Along the edge, right foot on ice: released on the ice | 64 | 0 | 0 |
| Plain snow, alarms | 79.6 robot-min | 0 | 0 |

Square-on is 21 against 3 discordant pairs, exact McNemar p = 0.0003. Without
the reflex 126 of the 128 fall.

**In missions**, seeds 160-179, four robots, reflex on, commit 7b7a444, paired:

| Mode | | Located | Assembled | Robots lost in 20 missions |
|---|---|---|---|---|
| coordinated | before | 18/20 | 18/20 | 2 |
| coordinated | after | 19/20 | 19/20 | 1 |
| independent | before | 19/20 | 0/20 | 4 |
| independent | after | 19/20 | 0/20 | 0 |

Six lost to one over forty missions: fewer on six, more on one, sign test
p = 0.125. The direction agrees with the harness and twenty seeds a mode cannot
show more than that.

**What got worse.** At 0.5 m/s and 45 degrees the new reflex releases with a
foot still on the ice 5 times in 32 against 1 in 32. All five stayed upright in
the harness; it is not traced. Back-outs take a median 4.6 s instead of 4.0 s.

**Less convenient ice.** Reflex as at ab9f1c3, harness seeds 10-25, n = 128 per
cell (four approaches, 32 each). Falls without the reflex / with it:

| Ice friction | Raised 2 mm | Flush with the snow |
|---|---|---|
| 0.05 | 128 / 15 | 128 / 96 |
| 0.08 | 116 / 1 | 102 / 62 |
| 0.12 | 23 / 0 | 1 / 0 |
| 0.15 | 0 / 0 | 0 / 0 |
| 0.40, control | 0 / 0, no alarm | 0 / 0, no alarm |

- **The reflex was relying on the 2 mm lip.** On flush ice the slip is felt
  about 12 cm later, with the pelvis 6 cm past the edge instead of 6 cm short.
  At friction 0.08 flush, 62 of 64 fall at 0.5 m/s and none of 64 at 0.25 m/s.
  The new reflex gets 36 of 128 on the same used seeds, and square-on at
  0.5 m/s is still 32 of 32.
- **At 0.05 it also fails slowly**: flush, square-on at 0.25 m/s, 32 of 32.
- **No alarm fired clear of the ice in any cell.**
- **The raised patch is less slippery than its number.** Soles sink up to 7 mm,
  so about 6 % of the load lands on the snow plane underneath: 0.099 under an
  upright foot for a nominal 0.08.
- **The lever that works is speed, not the reflex.** At 0.25 m/s nothing fell
  in any 0.08 cell, raised or flush. Sweeping slower over unknown ground was
  not tried in missions.

The mission tables under "Results" have since been rerun with this reflex. The
radio and team-size studies above have not: they are from commit 928f08f.

## Flush ice, and how fast to sweep

The reflex study said the reflex leans on the patch's 2 mm lip and that speed is
the lever. This puts both into missions. `FleetSim(flush=True)` builds the
ground as coplanar tiles cut round the patches, so a foot on ice touches only
ice; with the option off the compiled model and every tick of state are
identical to before. The sliding block reads snow 0.395 and ice 0.081 on both
grounds. Under a walking robot's feet the raised patch gives 0.105, because
7.7 % of the load lands on the snow plane beneath it, and the flush patch 0.080.

Four robots, coordinated, clean radio, new reflex, commit 7246561. Seeds
180-199, the same twenty in every cell. The design was fixed before any mission
ran and nothing was tuned or rerun. Rows are in `results/fleet_flush.json`.

| Ice | Sweep m/s | Located | Assembled | Robots lost in 20 | Median s to assemble | Hit the 100 s limit |
|---|---|---|---|---|---|---|
| raised | 0.5 | 20/20 | 20/20 | 0 | 36.2 | 0 |
| raised | 0.35 | 20/20 | 19/20 | 1 | 56.9 | 1 |
| raised | 0.25 | 19/20 | 15/20 | 0 | 61.3 | 5 |
| flush | 0.5 | 20/20 | 14/20 | 23 | 33.5 | 0 |
| flush | 0.35 | 20/20 | 20/20 | 0 | 50.4 | 0 |
| flush | 0.25 | 18/20 | 16/20 | 0 | 65.1 | 4 |

Controls: the raised 0.5 cell matches an unpatched run on 20 of 20 seeds, and
with the "ice" at snow friction both grounds give 20/20 assembled, nobody lost
and no alarm. Robots actually made 0.41, 0.28 and 0.18 m/s for 0.5, 0.35 and
0.25 asked.

- **Flush ice at the current sweep speed costs about a robot a mission.** Lost
  0 to 23, more on 16 seeds and fewer on none (sign test p = 0.00003), and six
  dig teams in twenty (McNemar p = 0.031). The beacon is still located 20/20.
  All 31 alarms fired with a foot already on the ice; 22 of the 23 robots fell
  in the back-out, a median 1.4 s after the alarm.
- **Sweeping at 0.35 m/s buys all of it back**: nobody lost in 33 alarms and
  20/20 assembled, a median 14.5 s later than today's mission on raised ice.
  That comparison was added after the results were in.
- **0.25 m/s is too slow for a 100 s mission.** Nobody is lost, but nine of
  forty missions run out of clock. Run on past the limit, all nine assemble by
  127 s.
- **The pinpointing robot walked at a fixed 0.35 m/s in every cell** and the
  pacing rule has an absolute floor, so the slow cells are not a clean scaling
  of the fast one.

### Where the safe speed is, and why it is not the default

A second agent then looked for the threshold and scored 0.35 m/s on fresh
seeds. Rows are in `results/fleet_speed.json`.

The reflex harness, flush ice at friction 0.08, reflex on, harness seeds
400-495. All 1,024 encounters were detected.

| Commanded m/s | Made m/s | Square-on falls | 45 degree falls | 45 degree, released with a foot on ice |
|---|---|---|---|---|
| 0.30 | 0.24 | 0/32 | 0/32 | 1/32 |
| 0.35 | 0.29 | 0/64 | 0/64 | 7/64 |
| 0.36 | 0.30 | 0/32 | 0/32 | 4/32 |
| 0.37 | 0.31 | 0/32 | 0/32 | 2/32 |
| 0.38 | 0.32 | 2/64 | 0/64 | 13/64 |
| 0.39 | 0.33 | 1/32 | 0/32 | 8/32 |
| 0.40 | 0.34 | 19/64 | 0/64 | 19/64 |
| 0.41 | 0.35 | 20/32 | 0/32 | 16/32 |
| 0.45 | 0.39 | 32/32 | 0/32 | 24/32 |

On raised ice the same harness loses 4 of 256 with no trend in speed.

Missions, seeds 220-239, twenty per cell, the same seeds in each, scored once:

| Ice | Sweep m/s | Located | Assembled | Robots lost in 20 | Median s to assemble | Hit the 100 s limit |
|---|---|---|---|---|---|---|
| flush | 0.5 | 20/20 | 18/20 | 17 | 37.0 | 0 |
| flush | 0.38 | 20/20 | 19/20 | 2 | 47.0 | 1 |
| flush | 0.35 | 20/20 | 20/20 | 0 | 53.2 | 0 |
| raised | 0.5 | 20/20 | 20/20 | 1 | 39.3 | 0 |
| raised | 0.38 | 20/20 | 19/20 | 1 | 52.1 | 1 |
| raised | 0.35 | 19/20 | 19/20 | 0 | 54.9 | 1 |

- **The cliff is sharp.** Square-on falls start at 0.38 m/s and reach one in
  three at 0.40. At 0.35, 0 of 64 puts the true rate under 4.6 % per encounter
  (95 % bound).
- **0.35 m/s holds on fresh seeds.** On flush ice robots lost go 17 to 0, fewer
  on 14 seeds and more on none (sign test p = 0.0001), and all twenty dig teams
  assemble. Over this set and the last, nobody was lost in 40 flush missions at
  0.35.
- **It costs about 16 s a mission and the clock.** On raised ice 0.35 is slower
  on 19 of 19 seeds, median 16.1 s, and one mission (seed 227) ran out of time:
  a robot fell 3 m behind, the sweep left a hole, and the second pass found the
  beacon at 116 s. On flush ice 3 of 20 missions assembled after 85 s.
- **0.38 m/s was tried as a compromise and rejected.** It looked clean on the
  development seeds (20/20, nobody lost). On fresh seeds it lost two robots on
  flush ice and one dig team on each ground. The acceptance rule was written
  down before the run.
- **Going fast over walked ground is not worth building.** Under 3 % of the
  metres a robot walks are over ground a teammate has already crossed. The
  busiest robot would save about 0.7 s in a 53 s mission. This is a measured
  bound, not a run.
- **A robot cannot tell the two kinds of ice apart from its own stop.** The
  slide after the alarm at 0.35 is 6.4 to 7.3 cm on flush ice and 5.0 to 7.7 cm
  on raised, so "slow down only on flush ice" has nothing to key on.
- **The default is still 0.5 m/s on raised ice.** `--sweep-speed 0.35` selects
  the safe speed. With no option the mission is tick for tick what it was. The
  default stays because 0.35 leaves too little of the 100 s limit until the
  second pass is quicker.
- **Not tested at 0.35**: any friction but 0.08, a lossy or short radio, other
  team sizes, gradual ice edges, ice met while turning.

### The realistic setup on the final code

Ice level with the snow, swept at 0.35 m/s, is the setup closest to a real
slope: `--flush --sweep-speed 0.35`. Run once on the code with everything
above merged (commit ed9062e), fresh seeds 400-419, reflex on, twenty missions
per row, the same seeds in each. Rows are in `results/fleet_realistic.json`.

| Ice | Sweep m/s | Radio | Located | Assembled | Robots lost in 20 | Median s to assemble | Assembled after 85 s |
|---|---|---|---|---|---|---|---|
| flush | 0.35 | on | 20/20 | 20/20 | 4 | 63.8 | 2 |
| flush | 0.35 | off | 20/20 | 1/20 | 1 | - | - |
| raised | 0.5 | on | 20/20 | 20/20 | 2 | 45.4 | 0 |
| flush | 0.5 | on | 20/20 | 13/20 | 21 | 41.3 | 0 |

- **The team does the whole job in all twenty**, a median 17.8 s later than
  the default setup on the same seeds (slower on 20 of 20). The slowest dig
  team stood at 92.9 s of 100.
- **Robots are lost at 0.35 after all: 4 in 20 missions.** The two earlier sets
  had none in 40, so the pooled figure is 4 in 60 missions. All four fell on
  ice during the reflex's back-out. Three of the four were helpers on their way
  to the dig, not sweepers. That is not the whole explanation: on the
  evaluator's forty missions at this setup 3 more were lost, and two of those
  were sweepers that met ice square-on. Pooled, 7 robots in 100 missions, 4 of
  them helpers. **Not fixed.**
- **Flush ice at the default speed is as bad as before**: 21 robots lost and 7
  dig teams, on a third seed set.

## Where the first pass loses time

Walking the 14 m field once is a 51 s walk at 0.35 m/s commanded and 34 s at
0.5. The team was taking 74 s and 53 s. An agent put every tick of every robot
into one category, so the terms add up to the gap exactly. Rows are in
`results/fleet_first_pass.json`.

Before any change, beacon out of reach so the whole field is walked, seeds
100-119, 20 missions and 80 robot-passes per column, mean seconds lost per
robot:

| Where the time goes | Flush ice, 0.35 m/s | Raised ice, 0.5 m/s |
|---|---|---|
| First pass, actual / clean walk | 74.3 / 50.5 | 53.4 / 33.8 |
| Waiting for a teammate behind | 14.0 (59 %) | 12.2 (61 %) |
| Line abreast, stale heartbeats | 1.7 (7 %) | 1.0 (5 %) |
| Reflex brake, back-out, settle | 3.3 (14 %) | 3.1 (16 %) |
| Turning on the spot | 0.8 (3 %) | 0.9 (4 %) |
| Detour round mapped ice | 3.6 (15 %) | 2.4 (12 %) |
| Other | 0.5 (2 %) | 0.4 (2 %) |

- **Three fifths of the lost time was waiting.** A robot that never met ice
  took 71.1 s over a 51.0 s walk, and 18.1 s of that was walking slowly so a
  teammate that had met ice could catch up, most of it at the 0.15 m/s floor.
- **The waiting helped nobody.** The robot behind was already walking flat
  out.
- **Robots that are not held up need no rule to stay abreast.** Four walking
  alone reach the far end within 0.1 s of each other.
- **Stale heartbeats cost 4 % of speed all the way.** Teammates' positions are
  a heartbeat old, so four robots exactly abreast each read themselves 2 to
  3 cm ahead and all four slowed down.
- **The "3 m behind" rule flickered.** On seed 102 one robot's lane moved 2.7 m
  and back eight times in 12 s and it never reached the far end.
- **One ice event costs the robot itself 14 s** (reflex 6, turning 1.5, detour
  6.5) and used to cost its teammates another 25 robot-seconds of waiting.

Three changes: a sweeper keeps pace only with teammates sweeping within 0.5 m
behind it or ahead; a robot that falls behind keeps its lane, and the line
closes up only when a robot goes down; and 5 cm of slack before a robot counts
itself ahead. Speeds are untouched.

Fresh seeds 420-439, n = 20 per cell, reflex on, clean radio, before and after
on the same seeds, scored once:

| | Flush ice, 0.35 m/s | Raised ice, 0.5 m/s |
|---|---|---|
| Located | 20 to 20 | 20 to 20 |
| Assembled | 19 to 20 | 20 to 20 |
| Robots lost | 2 to 3 | 1 to 2 |
| Median s to locate | 43.0 to 35.5 | 32.6 to 25.5 |
| Median s to assemble | 52.7 to 49.5 | 41.6 to 34.5 |
| Located sooner, paired | 20 of 20, median 6.2 s, p < 0.0001 | 20 of 20, median 8.0 s, p < 0.0001 |
| Assembled sooner, paired | 18 of 19, mean 5.7 s, p = 0.0001 | 19 of 20, mean 6.5 s, p < 0.0001 |

With the beacon out of reach on flush ice at 0.35 m/s, same seeds: the first
robot reaches the far end at a median 51.0 s (was 68.8 s, sooner on 20 of 20),
the second pass starts at 57.0 s (was 70.0 s, sooner on 20 of 20), and no
standing robot failed to reach the far end (was 2).

- **A robot that never meets ice now takes 51.0 s**, the clean walk.
- **Checked on the merged code against the commit before it**, seeds 200-219
  and 20-39, reflex and radio on, default setup: 40/40 assembled in both, 2
  and 3 robots lost, located sooner on 37 of 40 and assembled sooner on 35 of
  40 (two missions about 11 s later). The slowest dig team stands at 66.6 s,
  where seeds 30 and 214 used to finish near 90 s.
- **The beacon is found sooner on every fresh seed**, both setups.
- **Less than half of that reaches the dig.** Median gain is 6 to 8 s on
  locating and 2 to 3 s on assembling: helpers are more spread out, and when
  the beacon is in the late robot's lane the others must walk back. One fresh
  seed assembles 8.6 s later.
- **Robots lost went up by one in every fresh cell** (7 to 10 over the three,
  two of which share seeds) and down on the development seeds (10 to 7), so 17
  and 17 over all seven cells. No test here separates them. There is a real
  mechanism: a quarter of ice encounters used to happen while crawling behind
  the line, and all of them are now at full pace. The agent's estimate is under
  one robot per 60 missions.
- **One lane trade left a large hole** (seed 422, beacon out of reach: 19.4 m2
  unswept by the first pass, was 3.6). A robot behind went round ice, passed
  inside the x of a teammate 10 m ahead, and the two traded lanes, because
  lanes are ranked on current x. The second pass covered it. A fix that ranks
  lanes by where a robot was first heard was tried after the score and not
  adopted: it fixed 422 and sent a robot along the far line into a teammate's
  space on 423. **Open.**
- **The last robot up is no sooner** (mean 0.3 s): its time is its own ice.
- **What is left of the gap is the reflex and the detour**, about 14 s per ice
  event. The keep-out disc is 1.75 m and the path goes round it from a start
  inside it.
- **Every mission changes.** The default mission is no longer tick for tick
  what it was. The tables under "Results" have been rerun on this code.
- **Not tested with this change**: short or lossy radios, other team sizes,
  and the radio study's agent variants, which still use the old 3 m rule.
- **Seeds 420-439 are used up**; three of them were looked at for the lane
  fix that was not adopted. The reserve 440-459 is untouched.

## The dig phase, checked for collisions

Three faults had been reported in passing near the beacon: a helper walking
through the robot on the beacon, robots fighting over dig positions on a bad
radio, and a parked pair falling when they turn. An agent counted them before
fixing anything. Rows are in `results/fleet_dig.json`.

Before any change, commit 37d659f, seeds 60-99 and 140-159, reflex on, 60
missions per radio:

| | Clean | 3 m radio | 80 % loss |
|---|---|---|---|
| Located and assembled | 60/60 | 60/60 | 60/60 |
| Robots lost after the beacon was pinpointed | 1 | 2 | 1 |
| ... of those, with a teammate within 1 m | 0 | 0 | 0 |
| Missions with two robots in contact on the dig | 1 | 0 | 0 |
| Missions with a dig-position conflict over 1 s | 0 | 8 | 13 |
| Longest conflict | 0.4 s | 8.5 s | 2.5 s |
| Conflicts that ended with both robots parked | 0 | 0 | 0 |
| Missions with a slow helper | 4 | 1 | 2 |

- **The dig phase loses nobody to a teammate.** Every robot lost after
  pinpointing went down on ice during the reflex's back-out, with the nearest
  teammate 1.5 m away.
- **Dig-position conflicts on a bad radio are real and harmless.** They are
  between helpers still walking. None ended with two robots on one position.
- **A parked pair turning does not fall**: 0 falls in 36 hand-built trials at
  0.4 to 0.6 m apart. They do touch (25 of 36), and at 0.4 m two of twelve
  pairs locked together for 12 and 17 s.
- **Walking through the robot on the beacon** was not seen in 180 missions. In
  a hand-built layout it is real: the helper pushed into the pinpointing robot
  for 26 to 31 s and never parked (3 trials).
- **The worst cases were not the reported ones.** Seed 80, clean radio: a plan
  threaded a 1 cm gap between two keep-out zones and a robot turned on the
  spot for 60 s; and a helper kept a waypoint left over from the sweep, walked
  3.7 m the wrong way, and the dig team stood at 96.0 s. Seed 97, 3 m radio: a
  robot inside three keep-out zones dithered between two ways out for 9 s.

What was changed:

| Change | Fault |
|---|---|
| A parked teammate within 0.9 m of the target shrinks in the planner instead of vanishing | walking through the robot on the beacon |
| Keep-out zones within 0.1 m of touching have the gap plugged | the 1 cm gap |
| With no path and several zones around, head away from all of them | boxed-in dither |
| A dig position within 0.55 m of a parked robot counts as taken | two robots on one position |
| A helper not yet parked takes a free position more than 1 m nearer | helper keeping a far-side position |
| A full ring sends the next robot one ring out, not onto the beacon | teams of five or six |
| A robot leaving a parked state steps apart from a close teammate before turning | parked pair in contact |

`test_fleet_route.py` gained 4 route cases, 9 dig-position cases and 2 walks.
The old code fails 8 of them.

Seeds 280-299, n = 20 per cell, the same seeds in each arm:

| Radio | Arm | Located | Assembled | Robots lost | Median s, located to assembled |
|---|---|---|---|---|---|
| clean | before | 20/20 | 20/20 | 0 | 7.7 |
| clean | all fixes | 20/20 | 20/20 | 0 | 7.8 |
| clean | without the waypoint reset | 20/20 | 20/20 | 0 | 8.2 |
| 3 m | before | 20/20 | 20/20 | 0 | 17.2 |
| 3 m | all fixes | 20/20 | 20/20 | 0 | 17.2 |
| 3 m | without the waypoint reset | 20/20 | 20/20 | 0 | 17.2 |
| 80 % loss | before | 19/20 | 19/20 | 0 | 8.6 |
| 80 % loss | all fixes | 20/20 | 20/20 | 0 | 8.5 |
| 80 % loss | without the waypoint reset | 20/20 | 20/20 | 0 | 8.5 |

- **Totals do not move, except one mission gained** at 80 % loss (seed 283):
  before, a sweeper stuck at a 7 cm gap for 60 s and the beacon was never
  found. One mission, sign test p = 1.0.
- **One fix was left out.** Dropping a stale waypoint when a robot is called
  to the beacon is right in principle and repairs seed 80. On fresh seeds it
  made one clean-radio mission 12.2 s slower (and one 20.2 s slower in the
  earlier scoring) because the new route met unmapped ice, and it gained 2.6 s
  once. "All fixes" has it. The third arm, without it, was rerun on these
  seeds after they had been looked at, so it is a check, not a fresh score.
  **The stale waypoint is a known open fault.**
- **One fix was wrong for a robot that is still moving, and was corrected at
  merge.** Shrinking a nearby teammate's keep-out zone instead of dropping it
  also applied to the pinpointing robot while it walks onto the beacon. A plan
  round where it stands now flips sides as it walks: on seed 214 a helper set
  off to pass in front of it, was re-planned behind it, turned on the spot and
  was walked into by the helper behind (38 contact episodes, dig team 4.2 s
  later). On seed 219 the changed route cost a robot on ice. A pinpointing
  robot is now left out of the plan until it parks, as before. Both seeds are
  back to what they were, with no contact.
- **The code as merged, on fresh seeds 300-319**, clean radio, reflex on,
  n = 20, against the commit before it: 20/20 assembled and 2 robots lost in
  both, and all 20 missions have the same outcome and times. No contact
  between robots in either. On seeds 200-219 and 20-39, 40/40 assembled and 2
  lost in both; two missions differ, by 0.1 s. The far-side layout still parks
  in 5.0 to 5.1 s with no contact (12 trials). The degraded-radio cells were not
  rerun on the merged code.
- **What the merged fixes cost**: the gap plug made one 3 m mission 12.7 s
  slower (seed 295: it closed a 9 cm gap the old code had walked through). The
  boxed-in rule made seed 296 about 2 s slower on two radios. The step-apart
  rule costs 1.4 to 2.6 s when it fires.
- **In the hand-built layouts**: far-side position, parked in 5.0 s with no
  contact, against 26 to 31 s of contact and never parked (3 trials). Parked
  pair at 0.4 m, contact in 0 of 12 against 12 of 12.
- **Seeds 260-279 are burned.** They were scored first on an earlier version;
  two rules were narrowed afterwards, so the table above is the reserve set.
- **Not fixed**: two helpers sent to the same point on the way round a hazard
  (brief contact, 80 % loss, seeds 265 and 272). Robots parked as little as
  0.4 m apart at the far end by the sweep. The pinpointing robot has the same
  stale-waypoint exposure.
- **Not verified**: teams of five or six (unit test only), and whether the
  "position taken" rule has fired in any mission.

## Walking back onto mapped ice

The independent evaluation found that about one alarm in eight was on ice the
team had already reported. An agent counted causes before changing anything,
then made one change. Rows are in `results/fleet_mapice.json`.

**Causes, on the code before the change** (commit 5f8b8a3, seeds 400-439 and
0-39, n = 80 missions per setup):

| Cause | Default | Realistic |
|---|---|---|
| Reflex events | 145 | 152 |
| On already-mapped ice | 13 | 21 |
| ... the planned leg ran within 0.15 m of ice no disc covered | 13 | 20 |
| ... the robot walked off a clear leg onto the ice | 0 | 1 |
| ... the target was inside a shrunk disc | 0 | 0 |
| ... a teammate's hazard had not arrived yet | 0 | 0 |
| Robots lost | 4 | 6 |
| ... in the back-out after first contact with a patch | 4 | 5 |

- **The disc was in the wrong place, not too small.** It is centred 0.78 m
  straight ahead of the alarm. A robot that meets a patch near one end of an
  edge, or at an angle, leaves ice outside it. Offline, over 887 first
  contacts, the old disc left ice more than 0.3 m outside it in 41 % of
  contacts and 77 % of oblique ones.
- **Most robots are lost on first contact, not on mapped ice**: 9 of 10. That
  is the reflex's back-out (`fleet_reflex.py`), which this change does not
  touch.

**The change.** One alarm maps two discs of the usual 1.3 m radius, 0.5 m
either side of the line the robot was walking, and broadcasts both
(`HAZARD_SPREAD`). Tried and dropped: wider clearance (fewer mapped alarms but
more alarms starting inside a zone, and slower), turning before walking near a
hazard, a third disc, shifting the pair toward the foot that slid, and spreads
of 0.35 and 0.65 m. `test_fleet_route.py` gained one case: an alarm 0.2 m from
the end of a 2 m edge. The old code fails it.

**Fresh seeds 380-399**, scored once, n = 20 per cell, before → after:

| | Realistic | Default | Realistic, beacon out of reach |
|---|---|---|---|
| Assembled | 20/20 → 20/20 | 20/20 → 20/20 | (not placed) |
| Robots lost | 0 → 1 | 0 → 0 | 1 → 0 |
| Reflex events | 35 → 36 | 36 → 34 | 54 → 47 |
| Events on mapped ice | 5 → 2 | 5 → 1 | 8 → 2 |
| Median s to assemble | 54.4 → 53.2 | 39.3 → 40.5 | |
| Ground never searched, mean m² | 16.6 → 16.5 | 16.4 → 16.5 | 0.0 → 0.0 |

- **Mapped-ice alarms fall by about two thirds**: 18 → 5 over the 60 fresh
  missions, fewer in 15 and more in 3, sign test p = 0.0075. No single cell is
  significant at n = 20. On the development seeds, 34 → 12 (p = 0.0005).
- **It does not show that robots are saved.** Lost robots are 1 → 1 on fresh
  seeds and 10 → 13 on development seeds (p = 0.375). Falls after a
  mapped-ice alarm went 1 → 4 on development seeds. The alarms that remain
  are mostly helpers coming at a patch at an angle after a back-out, which is
  the dangerous case.
- **What it costs.** 0.4 to 1.0 s more to assemble (default cell: slower on
  12 seeds, faster on 3, p = 0.035). About 13 m² of field inside hazard discs
  instead of 9 to 10. On development seeds, robot-robot contact in 3
  realistic missions instead of 0: on seed 414 the wider hazard closed one
  route and two helpers took the same ring waypoints side by side for 13.6 s.
  No contact on the fresh seeds. On seed 384 a dig position fell inside the
  larger zone; that robot was the one lost in the realistic cell.
- **Seed 637**, the realistic stall the independent evaluation left open:
  two robots met patches they had mapped, the second oblique, and its disc
  closed the short way in. Both remaining helpers took the long way round and
  were still walking at 100 s. With the change neither repeat alarm happens
  and the team assembles at 58.9 s. One mission, used only for this trace.
- **Fault found outside the change.** The back-out goes 0.6 m back along the
  robot's own path, not 0.6 m away from the ice. On seeds 11 and 384 it
  released a robot with a foot still 0.61 and 0.10 m inside the patch, and
  each fell within a second, before the slip detector re-arms. 2 times in 120
  fresh missions, 7 in 160 development missions after the change, 5 before.
  **Open.**
- **Checked on the merged code**, seeds 200-219 and 20-39, default setup,
  against commit 5f8b8a3: 40/40 assembled and 3 robots lost in both, the same
  robots on the same seeds. The dig team stands later on 19 seeds and sooner
  on 6 (p = 0.015), mean +0.55 s; medians 32.5 → 33.1 s and 43.7 → 46.6 s.
  The cost in time is real.

## What went wrong on the way, and what it taught

The first planner stepped to one side of the first hazard in its way. It failed
three separate ways, each found by tracing one mission:

| seed | what happened | cause |
|---|---|---|
| 8 | A robot facing two hazard discs side by side replanned left, right, left for 36 s and walked back onto the ice | no commitment between ticks |
| 21, 25 | A robot backed off a patch and walked straight back in, every six seconds; six reflex events on one patch, two robots lost | a rule that skipped obstacles beside the target, meant for parked teammates, also skipped ice |
| 40 | A second hazard found during a detour inherited "pass on the right" from the first; thirteen reflex events on one patch | remembered side, and no check that the leg to the waypoint was clear |

The third was found by the agent running the radio study, with the mechanism.
After that the heuristic was replaced by a small visibility-graph planner
(`plan_path`): nodes around each inflated hazard disc, an edge only where the
whole leg is clear, shortest path, a committed first waypoint. "The leg is
clear" became a property of every edge. Two bugs in the replacement were caught
before it was committed: a 5 cm tolerance that let a robot ratchet into a
keep-out zone one replan at a time, and waypoints that landed inside the walking
controller's 25 cm "arrived" distance, on which two robots stood for 70 s.

Other things the missions exposed:

- **A scoring bug hid a success.** "Assembled" first required every team
  member's command to be exactly zero on the same tick. Three robots stood round
  the beacon and the mission was scored a failure.
- **A queue at the dig site.** The first helper to park blocked the two behind
  it, which waited 80 s for a teammate that was never going to move. Parked
  teammates are now obstacles to walk round, not something to wait for.
- **Standing is not a zero command for this policy.** A robot told to hold
  drifted half a metre in six seconds. Holding now steps back past 25 cm.
- **Hard yaw reversals drop the robot on plain snow.** Three of nine one-minute
  runs flipping the yaw rate at 0.5 m/s. The mission slew-limits it.
- **Held-out seeds earned their keep.** The skip-the-hazard regression raised
  robots lost per mission from 0.10 to 0.40 on the seeds being debugged and
  showed as 0.65 on fresh ones. Each round of debugging used up a seed set, and
  the evaluation moved to a new one three times.

## What is NOT claimed

- **This is not particle snow.** The ground is a friction surface with ice
  patches. A field this size in MPM is a few hundred thousand particles, and the
  single-robot MPM scene does not yet pass its own sanity check
  (`NEWTON_TRACK.md`, "Snow"). The footprints and drifts in the film are drawn by
  the renderer.
- **The ice in the main tables is easy to detect, and the reflex needs that.**
  Patches stand 2 mm proud of the snow with a sharp edge and one friction
  value. On flush ice of the same friction the team loses about a robot a
  mission at the default sweep speed, and 4 robots in 60 missions at 0.35 m/s
  (`--sweep-speed 0.35`; "Flush ice, and how fast to sweep"). A gradual edge,
  and a robot that meets ice while turning or standing, were not tested.
- **The world is flat and the sensor is simple.** No slope, no wind, a
  transceiver with clean range and bearing inside 2 m and nothing outside it.
- **The radio is perfect** in the main tables. On degraded radios the team
  assembles 20/20 up to 95 % packet loss and 19/20 at a 3 m range, on twenty
  fresh seeds at commit ed9062e. That is from before the sweep stopped waiting
  for robots behind, and has not been rerun since.
- **The second pass is lightly tested where it matters most.** With the reflex
  on and a clean radio, three fresh missions in all have needed one (seed 214,
  and the evaluator's 619 and 603).
- **Ice more slippery than 0.08.** At 0.05 the team lost 6 robots in 20
  missions where it lost none at 0.08 ("What an independent evaluation
  found").
- **Robots know exactly where they are.** Each has a noise-free pose in a
  shared frame and a shared clock, and the reflex reads noise-free body
  velocities. No localisation error is modelled.
- **Robots lost are counted only until a mission ends**, and a mission with
  the radio on ends at assembly, sooner than one with it off. The two columns
  are not the same exposure.
- **Medians of time are over the missions that succeeded.**
- **Two rules lean on how the levels are generated.** Mapped hazard discs are
  left out of the second pass and of the dig positions, which is safe only
  because the generator keeps the beacon 1.6 m clear of ice.
- **No robot gets up.** Every loss is permanent.
- **One field size, one ice density.** Team size was varied from three to six
  on the same field only.

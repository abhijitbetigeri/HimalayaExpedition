# Raw rows behind FLEET.md

Per-mission rows from the agents' scratch folders, for claims in FLEET.md that
had no file in the repo (found by the independent evaluation). Each file is a
dictionary from the original scratch path to that file's rows. Scalars and
short lists are kept; per-tick traces are dropped. These are not regenerated
by any script here: they are a record.

| File | Behind which section |
|---|---|
| `relay.json` | Relaying, and the hole in the sweep |
| `seed30.json` | The seed 30 trace and the sweep-hole frequency |
| `pass2.json` | A second pass over what the line missed |
| `pass2_latency.json` | Starting the second pass sooner |
| `farend.json` | The lane split at the far end |
| `first_pass.json` | Where the first pass loses time (paired tables) |
| `dig.json` | The dig phase, checked for collisions (the 180 missions before any change, the burned first scoring, the hand-built layouts) |
| `merge_checks.json` | Every "checked on the merged code" statement: the 40-mission regressions run at each merge (including the mapped-ice merge, `mapicemerge/`), seed 214 on commit b58b212, the fresh-seed check of the dig merge |

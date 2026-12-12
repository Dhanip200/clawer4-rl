# Research plan: blind all-terrain walking for CLAWER-4

*Started 20 Nov 2026. Author: Dhanip200.*

## 1. The question (one sentence)

> **Can a cheap 12-servo quadruped learn to walk over rough ground, slopes and small steps using only what it can "feel"
> (servo angle, speed and load + an IMU), with no camera or lidar, and how much does the servo load feedback help?**

"Blind" walking like this is how big research robots (ANYmal, Unitree) cross rough ground. Our twist: doing it on a
**1.7 kg robot with hobby bus servos and an ESP32**, where the sensors are coarse and slow.

## 2. What the robot can feel

### Servo feedback (ST3020, checked in the SCServo library `SMS_STS.h`)
One `FeedBack(id)` call reads all of these from a servo at once (registers 56 to 70):

| Reading | Function | Use for terrain |
|---|---|---|
| Position (4096 steps/turn) | `ReadPos` | Joint angles (the policy already uses them) |
| Speed | `ReadSpeed` | Joint speeds (already used) |
| **Load** (0 to 1000, % of motor drive) | `ReadLoad` | **Is this foot on the ground? Is the leg blocked by a step?** |
| **Current** | `ReadCurrent` | Same as load, plus energy use |
| Voltage, temperature | `ReadVoltage`, `ReadTemper` | Safety only (low battery, overheating) |

### IMU
The Waveshare General Driver board **already has an IMU built in: the QMI8658** (I2C SDA 32 / SCL 33). It gives the same
tilt and spin readings as an MPU6050.
- If you still want the MPU6050, it can share the same I2C pins (address 0x68, no clash with the QMI8658 at 0x6B).
- Pick **one** IMU for the policy and use the same one in every test.

## 3. Hypotheses (what we expect, written down *before* testing)

- **H1:** A policy trained on mixed terrain crosses rough ground and small steps much more often than the current flat-ground policy.
- **H2:** Adding servo **load** to the observations raises the step-climbing success rate, because the robot can feel when a leg hits a step.
- **H3:** A short **history** of past readings (the last ~10 steps) helps more than a single reading, because the robot can work out
  what the ground is like from how its legs have been moving.
- **H4:** Not all randomisation matters. Servo strength and delay matter more for sim-to-real than mass or friction.

## 4. Honest limits

- Body height is about **10 cm**, so normal house stairs (about **17 cm**) are taller than the robot's legs can reach.
  The target is **small steps of 2 to 6 cm** (books, door sills, kerbs) and the **highest step it can climb** becomes a result.
- Servo load is coarse and noisy, so it has to be measured on the real robot before it is trusted in the sim.
- Reading 12 servos must fit inside the 20 ms control step. Not measured yet (`firmware/hw_check` prints it).

## 5. Method

### 5.1 Terrain in simulation (MuJoCo heightfield)
Flat → small random bumps → slopes (5 to 20°) → single steps (1 to 8 cm) → stair runs.
**Curriculum:** each robot starts on easy ground and moves to harder ground when it walks well, and back down when it falls.

### 5.2 Policies to compare (the experiments)

| Name | Trained on | Sees | Purpose |
|---|---|---|---|
| **B0** sine trot | n/a | nothing | Hand-made baseline |
| **B1** flat policy | flat | angles, speeds, IMU | The policy we already have |
| **P1** terrain | terrain | angles, speeds, IMU | Tests H1 |
| **P2** terrain + load | terrain | P1 + servo load | Tests H2 |
| **P3** terrain + load + history | terrain | P2 over the last 10 steps | Tests H3 |
| *(optional)* **P4** teacher-student | terrain | teacher sees the ground; student copies it from P3's inputs | Stretch goal |

Randomisation ablation for H4: train P2 with one randomisation switched off each time (mass, friction, servo strength, delay, sensor noise).

### 5.3 Making load realistic in the sim
In MuJoCo, load ≈ `actuator_force / max_torque × 1000`. On the real robot: hold a leg still, hang known weights on it,
and log `ReadLoad`. Fit that line and add the measured noise to the sim.

## 6. How we measure (same for every policy)

**Sim:** 1,000 runs per terrain level.
**Real:** a fixed obstacle course, **10 tries each**, filmed:

| Test | Levels |
|---|---|
| Flat floor, carpet, grass | speed and falls |
| Slope (board + books) | 5°, 10°, 15°, 20° |
| Single step (books) | 2, 4, 6 cm (higher if it manages) |
| Rough patch (small stones / cables) | cross or not |

**Numbers recorded:**
1. **Success rate**: % of tries that cross without falling
2. **Highest step** climbed with ≥ 80% success
3. **Speed** compared with the command
4. **Energy**: average servo current (lower = better)
5. **Sim-to-real gap**: sim success minus real success

## 7. Steps (one small step at a time)

| # | Step | Status |
|---|---|---|
| 1 | Run `hw_check` on the real robot: servo IDs, load readings, IMU, read time | ⏸️ waiting for the robot |
| 2 | Measure the real robot: weight, joint limits, servo directions, load-vs-weight line | ⬜ |
| 3 | Retrain B1 (the flat policy was lost) and save it | ✅ 21 Nov: 50M steps, 54.7 min on a T4, final score 44.4, walks 0.196 m/s for a 0.2 command (1.96 m in 10 s, 0 m sideways). Brain: `clawer4_policy.params`, video: `media/walk_b1.mp4` |
| 4 | Add terrain + curriculum to the sim | ✅ 22 Nov: env `Clawer4Walk(terrain=True)` starts robots on tile start patches (random kind, random facing), levels up/down at episode end, foot contact + fall check now measured from the ground under the robot. `tools/test_terrain_env.py` passes. Colab practice run OK 22 Nov (score 4.4 → 11.3, robot stands; files in `final-quad-rl\p1-practice-221126`) |
| 5 | Add load (+ noise) to the sim, train P1, P2, P3 | 🟡 P1 trained 24 Nov (run 3; runs 1 and 2 were lost). Load and history coded, P2 and P3 not trained yet |
| 6 | Sim results table + graphs | 🟡 24 Nov: `rl/evaluate.py` + `tools/plot_results.py`, first B1 vs P1 results (section 7.1). Preliminary: same map P1 trained on |
| 7 | Run the policy on the ESP32 (legs in the air first) | ⬜ |
| 8 | Real obstacle course, all policies | ⬜ |
| 9 | Write-up: a 4-page workshop-style paper + video + GitHub | ⬜ |

### 7.1 First sim results: B1 vs P1 (24 Nov, preliminary)

Kaggle Commit version 5, code `d04295f`. 200 tries per box, told to walk 0.2 m/s, 15 s, random facing, same starts for both brains.
Success = gets 1.2 m (square distance) from the tile centre without falling; the last stair step is at 1.1 m. No physics errors.
Success rate in %:

| Ground | Brain | L0 | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|---|---|
| Bumps | B1 | 100 | 100 | 100 | 99.5 | 89.5 | 54.5 |
| | P1 | 100 | 100 | 100 | 100 | 100 | 99.5 |
| Slope (2-20°) | B1 | 100 | 0 | 0 | 0 | 0 | 0 |
| | P1 | 100 | 100 | 100 | 100 | 100 | 100 |
| Stairs up (1-6 cm) | B1 | 100 | 0 | 0 | 0 | 0 | 0 |
| | P1 | 100 | 100 | 90 | 5.5 | 0 | 0 |
| Stairs down (1-6 cm) | B1 | 25.5 | 0 | 0 | 0 | 0 | 0 |
| | P1 | 100 | 100 | 84.5 | 45.5 | 28 | 5 |
| Blocks (1-5 cm) | B1 | 100 | 100 | 99.5 | 90.5 | 93.5 | 73.5 |
| | P1 | 100 | 100 | 96.5 | 81 | 76.5 | 53 |

- **Highest step with >= 80% success:** P1 3 cm up and 3 cm down; B1 1 cm up, none of the tested steps down.
- **H1 so far:** supported on slopes, stairs and the hardest bumps; not on blocks, where B1 did better on these layouts.
- P1 falls at the steps (stairs down: typical furthest point ~0.27 m, at the first step); B1 mostly gets stuck, P1 mostly falls.
- Sideways drift per try: P1 0.23-0.45 m where it mostly succeeds, B1 0.04-0.1 m on easy ground but 0.2-0.37 m on harder blocks and
  0.35 m on 1 cm stairs up. Servo effort on the same easy ground: P1 ~27%, B1 ~25%.

**Do not quote these yet, because:**
1. P1 was tested on the **same terrain map it trained on**. An unseen map is needed.
2. Each level has **one fixed layout** of bumps and boxes, so 200 robots are not 200 independent tests. Blocks depend strongly on
   direction (level 3: P1 51/51 facing -x, 34/53 facing +y; B1 is also weakest on the same sides). The 95% ranges are too narrow there.
3. One training run per brain, so training luck is not covered.
4. B1 stops on any tilt above level 0. Likely because it never saw tilt in training (5.6° is about 5x its usual input spread); not proven.
5. B1 did not see rough ground in training, so it is a weak baseline on purpose. The fair rivals come later (P2, P3).

**Test flaw found and fixed:** the first full run (version 4) put the finish line at 1.30 m, but some neighbouring tiles rise like a
wall at 1.5 m and stop P1 at ~1.28 m (it looked "stuck" on 23% of easy bumps). Moved to 1.20 m and rerun. Version 4 numbers are not used.
Part of the version 4 to 5 improvement may also come from the closer line.
Checked with the per-robot file: on bumps and slope level 5, P1 now succeeds in all directions.

**The same walls are in the TRAINING ground.** Rough estimate (simple geometry, no physics): a perfect robot walks into a wall taller than
6 cm in about 1 in 8 episodes on bumps, slope and stairs down (levels 1-4), 3-5% on stairs up, 0% on blocks.
Fix: flat gaps between tiles in `terrain.py`. Then P1 must be retrained to be comparable with P2.

Files: `final-quad-rl\p1-241126` (summary csv + 2 graphs), `final-quad-rl\new-rl-211126` (per-robot csv). Not in the repo yet.

## ▶️ Next session (start here)

**Where we are (24 Nov, 16:20):**
- **P1 is trained (run #3, Kaggle Commit version 3, fixed level rule).** 52.9M steps in 462 min. Score on level 0: 4.4 (0M), 21.97 (5.6M),
  31.64 (11.1M), 36.91 (19.5M), then flat 35.4-37.8; final **37.79**. Average training level 0.17 (7.7M), 1.08 (12.6M), 1.80 (19.8M),
  2.3-2.8 (30-40M), about **2.8-3.0 / 5** at the end (run #2 never passed 0.36 in the lines seen).
- One 10 s video each on level 2, told to walk 0.2 m/s: bumps +1.88 m forward (0.188 m/s), drifted 0.64 m sideways; stairs up +1.29 m
  (0.129 m/s), drifted 0.53 m sideways. No fall in either. One try each, so not a measurement.
- Files in `final-quad-rl\p1-241126` (brain, backup = identical to the brain, 2 videos); copies in the repo (`clawer4_p1.params`, `media/`).
- **P1 run #2 (Kaggle interactive session) was lost.** Scores 4.4, 13.3, 21.0, 26.6, 31.7, 33.8, 36.6, 38.2 (0 to 19.5M steps);
  last line seen 21.6M, nothing downloaded. Average level stayed ~0.1-0.36 / 5. A Colab copy was lost at 4.6M.
- **Level rule fixed (`f6e4c5d`).** The old rule compared straight-line distance from the start with the total distance commanded,
  so robots told to turn failed even when they obeyed. New rule: progress along the commanded direction, and the robot must get
  0.6 m from its start. Simulated perfect robot, up / down per episode: old 14.6% / 39.5%, new 83.6% / 0%.
  Real B1 brain, full physics, level 0, 16 robots, same episodes: old 1 up / 6 down, new 8 up / 0 down.
- Runs #1 and #2 used the old rule, so their levels are not comparable with later runs. The score is
  measured on fresh robots that start at level 0, so it is roughly comparable, but says nothing about harder ground.
- Servo load (`--load`, P2) and history (`--history 10`, P3) are coded and tested on the CPU, not trained.
- Kaggle Commit works: practice run (version 2) and P1 both kept their files in Output. Kaggle says "Successfully ran" even when
  training crashed (version 1), so always check the log and the files.

**Real speed:** rough-ground training is ~**0.1M steps/min** on a T4 (both Kaggle and Colab), so a 50M run takes
**~7.5 h**. (The earlier "0.5M steps/min, 1 h 50 min" figure was wrong. Flat B1 runs ~0.9M/min.)

**What went wrong (lessons):**
- `files.download` needs the browser tab connected; each download also opens a Chrome "Save as" window that freezes the tab until someone clicks Save.
- The laptop must not sleep (sleep when plugged in = Never, done 23 Nov).
- Never run the training cell twice in one Colab session (it crashes); restart the session first.
- Average-level print fixed (`3096d6f`: divided by episode length).
- Colab free GPU runs out after a few long runs (resets in ~12-24 h). Colab also disconnects long runs.
- Google Drive mount needs the user to click the Google sign-in pop-up (Claude's Chrome control cannot reach it).
- Kaggle: Commit version 1 looked queued for hours on 23 Nov, but it had ended after 1 min 17 s (old jax[cuda12] install cell).
  Don't `pip install jax[cuda12]` on Kaggle (clashes with its jax-cuda13 plugin, fixed in `11f163a`).

- **Interactive Kaggle sessions are not safe for long runs:** Kaggle asks "Are you still there?" after 40 min without edits, and
  the files are lost when the session ends. Use Save & Run All (Commit), and don't leave a sleep cell in the notebook.

**Next step (24 Nov):**
1. New test maps: several random layouts P1 has never seen, flat gaps between tiles. Build and check on the laptop, then retest B1 and P1
   (about 1 h 20 min of GPU per full test).
2. Find out why P1 falls on blocks and drifts sideways.
3. Decide: put flat gaps in the training ground and retrain P1 (~8 h) before P2, or train P2 on the current ground.
   Check how many of the week's 30 Kaggle GPU hours are left first.

**Then:** train **P2** (load is already in the sim).

**Plan until the robot arrives:**

| Day | Task |
|---|---|
| Sat 21 | Rough ground + levels in training (above) |
| Sun 22 | Add servo **load** to the sim (with noise) |
| Mon 23 | Train P1 (rough ground): run #2 lost; DONE 24 Nov (run #3, score 37.79, level ~2.9) |
| Tue 24 | Check P1 videos; servo load in the sim DONE 24 Nov (`ae16d5c`, `--load`); P2 (~7.5 h) after P1 is checked |
| Wed 25 | Train P3 (+ history), if time. Code DONE 24 Nov (`--history 10`) |
| Thu 26 | Test all policies in sim: results table + graphs |
| Fri 27 | Read Rudin 2022 (simple summary) |
| Sat 28 | Real-robot prep: ESP32 brain program, obstacle course plan |
| 29+ | Robot: run `hw_check`, measure it, then legs-in-the-air test |

**Colab tips (learned the hard way):**
- Open the notebook from the "Open in Colab" badge (it clones the GitHub repo, so **push code changes first**).
- Keep the laptop plugged in, awake and the tab open for the whole run.
- Chrome asks where to save each file. Save into `OneDrive\...\Documents\final-quad-rl\<run name>\`.
- `train.py` now saves a backup brain at every score check and downloads it every ~10 min. If downloads don't appear,
  use the Files panel (folder icon on the left) → right-click the file → Download, **before** closing the session.

**Not on GitHub yet:** the terrain files, this plan, `clawer4_policy.params`, `media/walk_b1.mp4`.
They must be pushed before Colab can train on rough ground.

## 8. Related work to read (one at a time, later)
- Lee et al. 2020, *Learning quadrupedal locomotion over challenging terrain* (Science Robotics): blind walking with a teacher-student setup.
- Rudin et al. 2022, *Learning to walk in minutes using massively parallel deep RL*: the terrain curriculum we copy.
- Kumar et al. 2021, *RMA: Rapid Motor Adaptation*: learning from a history of readings.

# Beat the Baseline: Which Pressing Metrics Add Value?

SkillCorner X PySport Analytics Cup 2.0 · Football · Defensive Positioning · **[3-minute video](VIDEO_URL)**

Dozens of published metrics measure pressing, each usually reported alone, with no comparison. Nobody knows which are progress and which are the same signal in a new shape.

This project **does not build a new pressing metric**. It sets a simple football-logic baseline, then scores every metric by how much better it orders real danger than the baseline does, on the same situations, with a paired interval: the **skill score**.

## Data and unit

- **Data:** the 20 A-League 2024/25 matches of the SkillCorner open data (tracking, dynamic events, phases of play).
- **Unit:** one **opponent possession phase**, set pieces excluded: **8,474 phases**, 9.0% of which lead to a shot.
- **Window:** every metric is measured in the phase's **first 2 seconds**, so it cannot see the outcome coming.
- **Why not teams:** 40 team-matches from 13 teams are too few to separate one metric from another.

## Method

**Target.** Does the phase lead to a shot? Model-free. EPV, xThreat and goals are robustness checks.

**Statistic.** Somers' D over pairs of phases: "when one phase is pressed harder than another, does it concede less?"
- D = 2·AUC − 1, so 0 is a coin flip.
- Pairs are formed **within the same out-of-possession phase type** (high, medium or low block, transition…).
- Each metric's direction was declared **before any result** (the first commit). Nothing was flipped afterwards.

**Skill** = D(metric) − D(baseline) on identical phases. Intervals come from 1,000 bootstrap draws of **whole matches**, shared by every metric, so every comparison is paired.

**The pre-registered baseline (B0).** Match the 10 outfield defenders to the 10 outfield attackers one to one (Hungarian algorithm) and take the mean pair distance: "how tightly is every attacker picked up?"

**The metrics.**

| Family | Metrics |
| --- | --- |
| Published, re-implemented on SkillCorner tracking | pressure zone (Andrienko et al., 2017); Pressing Intensity from time-to-intercept (Bekkers, 2024); space control (Taki & Hasegawa, 2000; Fernández & Bornn, 2018); compactness (Frencken et al., 2011); pressers within 5 m and closing speed |
| SkillCorner's own fields | pressing engagements, xLoss, overall pressure, defensive line height, block size |
| Team-style KPIs | PPDA (Trainor, 2014); pressing chains per minute |
| Placebos | random noise; baseline plus noise |

## Results

![Figure 1](results/figure.png)

**Figure 1.** Somers' D per metric (black) and within 10 m bins of ball location (green). Red: pre-registered baseline. Blue: ball location alone.

**1. The skill score caught my own baseline.** B0 scores **D = −0.083 [−0.161, −0.011]**: worse than a coin. Tight matching does not mean safety. It happens when the attack has pushed players up and the defence has dropped onto them, exactly when shots come. Pressing Intensity (rank correlation 0.54 with B0), block compactness and SkillCorner's overall pressure share the flaw: all score at or below zero. Without a comparison, any of them could have shipped as a "pressing index".

**2. Nothing beats knowing where the ball is.** The plainest reference, added after B0 failed, is the phase start's distance from goal (L0): **D = +0.115 [+0.091, +0.139]**. **No pressing metric beats it, and 13 of 15 are significantly worse.**

**3. What survives.** Once location is held fixed (green), three metrics still carry real information:
- PPDA, **+0.106 [+0.037, +0.168]**;
- the closing speed of the two nearest defenders, **+0.057 [+0.011, +0.105]**;
- SkillCorner's pressing engagements, **+0.042 [+0.001, +0.074]**.

What matters is defenders *moving toward* the ball, not standing near it. Space control and line height look useful alone (D ≈ +0.05 to +0.07) but are location in disguise: beyond location they drop to about zero.

**Robustness.** With EPV or xThreat as the target, location again ranks first, B0 is again negative and no metric beats location. Closing speed is the only metric that adds beyond location on both; PPDA's extra signal does not survive xThreat. Goals are too rare to rank anything: the random placebo scores +0.06. All numbers: [`results/`](results/).

## Why the skill score matters

Most metrics tested here are location in disguise or symptoms of danger rather than causes. Reported alone, each would have looked "significant". Two habits would change how defensive analytics is built:
1. **State the reference first.** Report every new metric as skill over a simple baseline, on the same data, with a paired interval.
2. **Check the reference itself.** A baseline must beat a coin, or every metric looks skilful against it. Here, almost every metric "beat" B0.

## Limitations

- **One league, 20 matches.** Phases of one match are not independent, hence the match bootstrap.
- **Team strength.** PPDA is a team-match aggregate: part of its signal may be who the team is.
- **Re-implementations.** Published metrics use their papers' default parameters; tuned versions may do better.
- **Associations only.** Defenders converge partly in reaction to danger.

## Reproduce and extend

```bash
git clone REPO_URL && cd REPO_NAME
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py --quick      # 3 matches, about 3 minutes
python main.py              # all 20: downloads 1.8 GB of open data once, then about 15 minutes
pytest                      # statistics tests (pair counting checked against the definition)
```

Data is downloaded from the [SkillCorner open data](https://github.com/SkillCorner/opendata) into `data/`, never redistributed.

**Add your metric** to `src/pressbench/metrics.py`, run `python main.py --rebuild`, and it joins the leaderboard.

```python
@metric("X1", good=+1, label="My pressing metric", source="me")
def my_metric(scene):          # scene: one frame, defending goal at -x
    return float(...)
```

`src/skillscore` is football-agnostic: skill with paired intervals for any signal against any baseline.

## References

Andrienko et al. (2017), *Data Min. Knowl. Disc.* · Bekkers (2024), arXiv:2501.04712 · Fernández & Bornn (2018), *MIT SSAC* · Frencken et al. (2011), *Eur. J. Sport Sci.* · Taki & Hasegawa (2000), *CGI* · Trainor (2014), StatsBomb · SkillCorner Dynamic Events and Phases of Play specifications (2025).

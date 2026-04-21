# Shake / Jitter Detection — Core Logic

Source: [smooth_trajectory_v3.py](../../foundation_model/easy-mirro/process_data/smooth_trajectory_v3.py)

---

## 1. Core Idea

> **Jitter always reverses velocity direction; smooth motion does not.**

The detector reduces an episode to a single scalar: the **fraction of
consecutive velocity pairs whose relative angle exceeds 90°**.

FFT-based high-frequency ratios were rejected because cm-scale positions
dominate the spectrum and mask mm-scale jitter. Direction reversal on unit
vectors is scale-invariant and far more discriminative.

---

## 2. Scoring Formula

```
vel[t]        = pos[t+1] − pos[t]
vel_unit[t]   = vel[t] / ||vel[t]||
reversal[t]   = (vel_unit[t] · vel_unit[t+1]) < 0        # angle > 90°
reversal_rate = mean(reversal[t])       # stationary frames excluded
score         = clip(reversal_rate / rv_cap, 0, 1)       # rv_cap = 0.30
```

Episode score = `max(score_L, score_R)` — either arm shaking condemns the
episode.

Calibration on the folding-skirt task: baseline 5–15%, genuine jitter 20–30%.
The bimodal gap around 15–20% is where the thresholds sit.

---

## 3. Decision Thresholds

| Constant | Default | Effect |
|----------|---------|--------|
| `drop_score`      | `0.70` (rev ≥ 21%) | Episode is **dropped** |
| `jitter_score`    | `0.50` (rev ≥ 15%) | Low-pass filter applied |
| `CLAMPED_SMOOTH`  | `5`  | > 5 clamped frames → force filter |
| `CLAMPED_DROPPED` | `12` | > 12 clamped frames → drop episode |

---

## 4. Decision Flow

```
episode_score = max(score_L, score_R)

score > drop_score (0.70)?             ──► DROP
                │ no
                ▼
clamp spikes (see spike_detction.md)
                │
clamped > CLAMPED_DROPPED (12)?        ──► DROP
                │ no
                ▼
score > jitter_score (0.50)
  OR clamped > CLAMPED_SMOOTH (5)?
    │                     │
   yes                    no
    ▼                     ▼
 SMOOTHED            clamped > 0 ? ── yes ► CLAMPED
                                 └─ no  ► SKIPPED
```

| Decision | Condition | Output |
|----------|-----------|--------|
| `DROPPED`  | `score > 0.70` **or** `clamped > 12` | Episode excluded |
| `SMOOTHED` | `score > 0.50` **or** `clamped > 5`  | Clamped + filtered HDF5 |
| `CLAMPED`  | `0 < clamped ≤ 5` and `score ≤ 0.50` | Spike-repaired HDF5 |
| `SKIPPED`  | No clamps, `score ≤ 0.50`            | Original file copied |

---

## 5. Spike Clamping

Per-frame spike detectors repair localized artifacts before the filter pass;
their combined mask feeds the `clamped` count that can escalate the decision.
See [spike_detction.md](./spike_detction.md).

---

## 6. Why This Layering Works

1. **Episode-level reversal score** cheaply rejects the worst cases and flags
   broadly jittery episodes — one number per arm.
2. **Per-frame spike clamps** catch isolated pathologies that wouldn't raise
   the episode-wide reversal rate.
3. **Spike count escalates the decision**: enough spikes trigger the global
   filter; too many drop the episode outright.

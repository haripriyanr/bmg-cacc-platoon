<div align="center">

# Bounded-Manoeuvre Gating for CACC Platoons

**A radar outlier gate that stops rejecting the measurements that matter most:
the ones that show the car ahead braking while V2V is down.**

[![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white&labelColor=171819)](#-quick-start)
[![MATLAB](https://img.shields.io/badge/MATLAB%20%2B%20Simulink-cross--checked-e7b58b?style=for-the-badge&labelColor=171819)](#-two-implementations-one-answer)
[![License](https://img.shields.io/badge/code%20license-MIT-blue?style=for-the-badge&labelColor=171819)](LICENSE)

**[The problem](#-the-problem-gate-lockout)** ·
**[Measured results](#-measured-not-promised)** ·
**[How it works](#-how-bmg-works)** ·
**[Quick start](#-quick-start)** ·
**[Reproduce everything](#-reproduce-every-number)**

<br/>

<img src="docs/images/replay_t8.png" alt="Unreal Engine replay of a simulated platoon during a V2V blackout and emergency brake" width="100%"/>

<sub>Unreal Engine replay of the simulated T8 run (V2V blackout during an emergency brake, fixed-gate supervisor).
The values in the bar are read from the simulation output, not animated by hand.</sub>

</div>

---

## Why this exists

Cooperative adaptive cruise control (CACC) lets cars follow closely by adding the predecessor's broadcast
acceleration to radar feedback. Many CACC designs estimate the car ahead with a Kalman filter and throw away
radar samples whose innovation fails a chi-square test, so that ghost targets never reach the controller.

That gate has a blind spot. When V2V packets stop, the filter assumes the car ahead keeps cruising. If it brakes
instead, the real radar gap falls faster than predicted and **the gate discards the genuine returns as ghosts**.
We call this *gate lockout*. This repository contains the analysis, the fix (BMG), ten comparison controllers,
held-out tests, a MATLAB/Simulink cross-check, and the result tables.

| Contribution | Where |
|---|---|
| **Lockout quantified:** from the filter's own matrices, and as the share of genuine radar samples rejected in simulation | [`analysis/gate_envelope.py`](src/python/analysis/gate_envelope.py), [`experiments/bmg_study.py`](src/python/experiments/bmg_study.py) |
| **Bounded-manoeuvre gate (BMG):** widens the gate by what the actuator limits allow since the last packet; adds no tuning parameter to the fixed gate | [`platoon/controllers/bmg.py`](src/python/platoon/controllers/bmg.py) (≈50 lines) |
| **Fair comparison:** PID, lead-lag ACC, CACC, the base paper's CKO-LQR, loss-adaptive LQR (also at a **matched headway**), and the two standard manoeuvring-target filters, **IMM** and **adaptive process noise** | [`platoon/controllers/`](src/python/platoon/controllers) |
| **Held-out, paired statistics:** every controller in every test, seeds never used during design, a fresh-seed scenario sweep, exact McNemar and Wilcoxon tests | [`results/tables/`](results/tables) |
| **Two implementations:** design quantities recomputed in MATLAB, follower loop rebuilt in Simulink | [`src/matlab/`](src/matlab) |

## 🔍 The problem: gate lockout

<img src="results/figures/paper_gate_envelope.png" alt="Fixed gate half-width versus gap error from an unseen brake" width="49%"/> <img src="results/figures/paper_gate_trace.png" alt="One held-out run: fixed gate rejects two genuine samples and collides, BMG accepts them" width="49%"/>

**Left:** after the last V2V packet the fixed gate (solid) widens only slowly through the covariance. The gap error
from an unseen 5.5 m/s² brake (dotted) crosses it after **0.30 s** (0.44 s for a 3 m/s² brake). After that, every
genuine radar sample fails the test. **Right:** one held-out run at 90 % radar dropout. The two radar samples that
arrive during the blackout already show the gap closing. The fixed gate rejects both and the follower collides
(minimum gap −3.65 m); BMG accepts them, brakes earlier and keeps 3.10 m.

## 📊 Measured, not promised

Every number below is read from a CSV in [`results/tables/`](results/tables).
All tests run on a nonlinear truth model (aerodynamic drag, rolling resistance, actuator saturation, ±15 %
mass/lag/drag spread per car, radar noise, ghosts and dropouts, delayed and bursty V2V) that is separate from the
linear model used for design.

### Joint V2V blackout + radar dropout (T9, 200 held-out seeds)

4 s V2V blackout starting 1 s before a 5.5 m/s² leader brake, 5 % radar ghosts.

| Controller | 50 % dropout | 80 % dropout | 90 % dropout | Cruise time gap |
|---|---:|---:|---:|---:|
| C1 PID (radar only) | 200 | 200 | 200 | 1.200 s |
| C2 lead-lag ACC (radar only) | 3 | 175 | 200 | 1.200 s |
| C3 CACC, fixed 0.5 s | 200 | 200 | 200 | 0.500 s |
| C4 CKO-LQR (base paper) | 60 | 200 | 200 | 0.500 s |
| C5 loss-adaptive LQR | 0 | 1 | 45 | 0.604 s |
| C5-M — same, headway matched to BMG | 0 | 2 | 47 | 0.687 s |
| FG — observer CACC, fixed chi-square gate | 0 | 56 | 170 | 0.693 s |
| IMM — interacting multiple model filter | 0 | 10 | 77 | 0.693 s |
| AQ — adaptive process noise | 0 | 25 | 124 | 0.693 s |
| HG — heuristic widened gate (hand-tuned) | 0 | 1 | 29 | 0.693 s |
| **BMG — bounded-manoeuvre gate** | **0** | **1** | **28** | 0.693 s |

Collisions out of 200 held-out seeds. At 90 % dropout, on the same seeds, BMG beats every controller except HG with
exact McNemar p < 0.001 (e.g. IMM: 60 runs where only IMM collided, 11 where only BMG did). Against HG it is 1 vs 0
(p = 1): BMG matches the hand-tuned gate without the hand tuning.

<img src="results/figures/paper_t9_collisions.png" alt="Collision share per controller and radar dropout" width="49%"/> <img src="results/figures/paper_gate_diagnostics.png" alt="Share of genuine and ghost radar samples rejected" width="49%"/>

| Radar samples rejected in T9 | Genuine 50 % | Genuine 80 % | Genuine 90 % | Ghosts 90 % |
|---|---:|---:|---:|---:|
| FG, fixed gate | 0.88 % | 6.58 % | **15.73 %** | 92.5 % |
| IMM | 0.53 % | 1.33 % | 5.83 % | 96.0 % |
| AQ | 0.69 % | 3.89 % | 11.88 % | 92.3 % |
| HG | 0.86 % | 1.07 % | 2.03 % | 76.7 % |
| **BMG** | 0.70 % | 1.00 % | **1.91 %** | 79.4 % |

IMM and AQ only widen the gate after the radar has shown a surprise; with sparse radar that evidence comes late.
The last column is the price of BMG: during a long silence a ±3 m ghost can fall inside the widened gate.

### Scenario sweep (T11, 100 fresh seeds per case)

Brake 3 / 4.5 / 6 m/s² × blackout starting 1.0 or 0.2 s before the brake, 90 % radar dropout. Collisions out of 600:

| C4 (base paper) | FG | AQ | IMM | C5-M | HG | **BMG** |
|---:|---:|---:|---:|---:|---:|---:|
| 467 | 331 | 272 | 180 | 105 | 71 | **71** |

BMG and HG reach the same outcome in every T11 run although they reject different samples.

### Random emergency braking (Monte Carlo, 200 paired scenarios)

Brake onset, deceleration (3–5.5 m/s²), ghost rate (0–10 %) and V2V blackouts drawn per seed.

| Controller | Collisions | 1st-percentile gap | Cruise time gap | RMS jerk |
|---|---:|---:|---:|---:|
| C1 PID | 55 | −8.63 m | 1.200 s | 164 m/s³ |
| C2 lead-lag ACC | 0 | 2.85 m | 1.200 s | 107 m/s³ |
| C3 CACC, fixed 0.5 s | 38 | −2.45 m | 0.500 s | 91 m/s³ |
| C4 CKO-LQR (base paper re-implementation) | 0 | 1.41 m | 0.500 s | 152 m/s³ |
| C5 loss-adaptive LQR | 0 | 1.71 m | 0.606 s | 171 m/s³ |
| C5-M matched headway | 0 | 2.17 m | 0.687 s | 174 m/s³ |
| FG fixed gate | 0 | 2.89 m | 0.692 s | 28 m/s³ |
| HG heuristic gate | 1 | 2.89 m | 0.692 s | 31 m/s³ |
| IMM filter | 0 | 2.88 m | 0.692 s | 29 m/s³ |
| AQ adaptive noise | 3 | −0.28 m | 0.697 s | 29 m/s³ |
| **BMG** | **0** | **2.89 m** | **0.692 s** | **30 m/s³** |

<img src="results/figures/paper_tradeoff.png" alt="Cruise time gap versus 1st percentile of minimum gap" width="49%"/> <img src="results/figures/paper_t3_ratio.png" alt="String-stability ratio in the sinusoidal test" width="49%"/>

In mixed traffic (T10: 0, 30, 60 and 100 % of cars with V2V, 200 seeds each) BMG had **no collision at any share**,
and neither had C2, C4, C5, C5-M, FG, HG, IMM or AQ; the fixed-headway CACC collided in 200, 200, 193 and 1 of 200
runs and PID in 57 at every share.

### Base paper, side by side

The base paper's experiment was re-run from its equations ([`paper_replication/`](src/python/paper_replication)).
Settling times printed in its Tables 4 (first car, all packets received) and 5 (sixth car, packet-loss error
fraction E, disturbance D1), and in our re-run (mean of 10 seeds):

| Case | LQR / PID, paper | LQR / PID, ours | CKO-LQR, paper | CKO-LQR, ours |
|---|---:|---:|---:|---:|
| PID, all packets | 11.1 s | 17.5 s | — | — |
| LQR, all packets | 4.84 s | 7.1 s | — | — |
| E = 0.5 | 851 s | 12.5 s | 728 s | 15.5 s |
| E = 0.3 | 826 s | 12.8 s | 675 s | 17.5 s |
| E = 0.1 | 797 s | 18.9 s | 635 s | 21.2 s |

LQR settles faster than PID in both. The paper's packet-loss times are on a different scale from ours, and it does
not state the disturbance length, so only orderings compare. It finds CKO-LQR faster than LQR at every E; our
re-run does not reproduce that, and the paper does not state the settings that would explain the difference. Its CKO-LQR (C4) was
also run in every test above.

### 🧮 Two implementations, one answer

| Check | Result |
|---|---|
| Phase margins, LQR gains, controllability/observability ranks, \|Γ\| peaks: Python vs MATLAB | largest difference 3.6 × 10⁻⁴ |
| String-stable headway table h_min(θ), 42 grid points | identical in Python and MATLAB |
| Follower loop in Simulink (ode4, 1 ms) vs independent Python RK4 | trajectories agree to 5 × 10⁻¹⁴ m |

<img src="results/figures/paper_hmin_crosscheck.png" alt="h_min from Python and MATLAB" width="49%"/> <img src="results/figures/paper_simulink_crosscheck.png" alt="Simulink versus Python spacing error" width="49%"/>

## ⚙️ How BMG works

Between packets the observer predicts the predecessor acceleration â(t) = a₀·e^(−t/τₚ), which stays between
min(a₀, 0) and max(a₀, 0). The true acceleration stays within the actuator limits [a_min, a_max]. Integrating the
difference twice over the silence s = packet age + delay bounds the gap error on each side:

```
b_close(s) = ½ (max(a₀,0) − a_min) s²        b_open(s) = ½ (a_max − min(a₀,0)) s²

accept radar sample  ⇔   −√(γ S_dd) − b_close(s)  ≤  ν  ≤  √(γ S_dd) + b_open(s)
```

The Kalman update itself is unchanged. With fresh V2V (s ≈ 0.1 s) the widening is 3 cm, so BMG behaves like the
fixed gate. The paper proves that, if no radar sample has been fused since the last packet and the remaining
innovation is Gaussian, a genuine sample is rejected with probability at most 1 % (γ = 6.63). The measured rates
above show how far that holds on the truth model.

```python
def envelope(self):
    t = self.packet_age + self.last_v2v_delay          # the packet's acceleration was valid when it was sent
    b_close = 0.5 * (max(self.a_at_loss, 0.0) - self.a_min) * t * t
    b_open  = 0.5 * (self.a_max - min(self.a_at_loss, 0.0)) * t * t
    return b_close, b_open
```

<img src="results/diagrams/architecture.png" alt="Observer-based CACC supervisor on the lead-lag CACC loop" width="100%"/>

<sub>The supervisor around the lead-lag CACC loop. FG and BMG differ only in the radar gate inside the Kalman observer.</sub>

## 🚀 Quick start

```powershell
git clone https://github.com/haripriyanr/bmg-cacc-platoon.git
cd bmg-cacc-platoon
uv sync                      # or: python -m venv .venv; .venv\Scripts\pip install -e .
```

Run one held-out joint-fault case and compare the two gates:

```powershell
$env:PYTHONPATH = "src/python"
.venv\Scripts\python -c "from experiments import bmg_study as b; [print(b._gate((c, 0.9, 9003))) for c in ('C6_CASHR', 'C8_BMG')]"
```

Linux/macOS: `export PYTHONPATH=src/python` and `.venv/bin/python` instead.

## 🔁 Reproduce every number

```powershell
.\reproduce.ps1              # Windows, 200 seeds per test as in the paper (about 2 h on 4 cores)
.\reproduce.ps1 -Seeds 20    # quick check
```
```bash
./reproduce.sh               # Linux / macOS
```

The script runs the design checks, the lockout analysis, T1–T3 and T8, the Monte Carlo test, T9 on held-out seeds,
mixed traffic, the BMG study, the extended study (IMM, AQ, T11) and the base-paper re-run, and writes the tables in
`results/tables/`. The figures are included as finished files in `results/`; the paper will be added here once it is published. The MATLAB/Simulink part runs separately: open MATLAB in `src/matlab` and call
`run_all` (needs Control System Toolbox and Simulink); then `python -m analysis.compare_design_check`.

| Seeds | Used for |
|---|---|
| 5000–5199 | Monte Carlo emergency braking |
| 8000–8029 | development of the joint-fault scenario (not reported) |
| 9000–9199 | held-out joint-fault test T9 |
| 8000–8199 | mixed-traffic test T10 |
| 10000–10099 | scenario sweep T11 (never used before) |

## 🗂️ Repository layout

| Folder | What is in it |
|---|---|
| [`src/python/platoon`](src/python/platoon) | Vehicle and truth models, sensors, V2V channel, Kalman observer, simulator and parameters |
| [`src/python/platoon/controllers`](src/python/platoon/controllers) | All controllers and gates (files listed below) |
| [`src/python/analysis`](src/python/analysis) | Design checks, gate-lockout analysis and the Simulink comparison |
| [`src/python/experiments`](src/python/experiments) | Monte Carlo, T1–T10, the BMG study, the extended study (IMM, AQ, T11) and the base-paper re-run |
| [`src/python/paper_replication`](src/python/paper_replication) | Re-implementation of the base paper's PID/LQR experiment |
| [`src/matlab/analysis`](src/matlab/analysis) | `verify_design.m` (Control System Toolbox) and `build_cacc_simulink.m` (scripted Simulink model) |
| [`src/matlab/paper_replication`](src/matlab/paper_replication) | Base-paper replica in MATLAB |
| [`src/matlab/results`](src/matlab/results) | MATLAB/Simulink outputs, including `cacc_follower.slx` |
| [`results/tables`](results/tables) | Every result CSV, including the per-seed raw runs |
| [`results/paper_headtohead`](results/paper_headtohead) | Settling-time results for the base-paper comparison |
| [`results/figures`](results/figures) | Result plots |
| [`results/diagrams`](results/diagrams) | Block diagram |
| [`docs/references_verified.md`](docs/references_verified.md) | Where each reference was checked |

| Controller file | Contains |
|---|---|
| [`classical.py`](src/python/platoon/controllers/classical.py) | C1–C3 |
| [`modern.py`](src/python/platoon/controllers/modern.py) | C4, C5, FG |
| [`bmg.py`](src/python/platoon/controllers/bmg.py) | BMG |
| [`manoeuvre_filters.py`](src/python/platoon/controllers/manoeuvre_filters.py) | IMM, AQ |
| [`candidates.py`](src/python/platoon/controllers/candidates.py) | HG, and exploratory variants not used in the paper |

| Name in the paper | Name in the code |
|---|---|
| C1 PID / C2 lead-lag / C3 CACC | `C1_PID` / `C2_LEADLAG` / `C3_CACC` |
| C4 CKO-LQR / C5 loss-adaptive / C5-M | `C4_CKOLQR` / `C5_LOSS_ADAPTIVE` / `C5_MATCHED` |
| FG (fixed gate) / HG (heuristic gate) / **BMG** | `C6_CASHR` / `C7_AIG` / **`C8_BMG`** |
| IMM filter / adaptive process noise (AQ) | `C9_IMM` / `C10_AQ` |

## ⚠️ Limitations

- All results are from simulation. The truth model has no tyre slip, road grade, brake-system delay or radar range
  limit, and every follower in a run uses the same controller.
- BMG rejected 79–80 % of ghosts in T9, against 93–100 % for the fixed gate: during a long silence a ±3 m ghost
  can fall inside the widened gate.
- The 1 % false-rejection bound needs its assumptions; the measured rate was 1.91 % at 90 % radar dropout.
- 28 of 200 runs still collide at 90 % radar dropout. The hand-tuned heuristic gate (HG) does as well (29 / 200 in
  T9, identical outcomes in T11); BMG's advantage over it is that it adds no tuning parameter.
- The scheduled headway amplifies speed oscillations along the platoon (ratio 1.215 in T3); the gate does not
  change this.
- C4 is our reading of the base paper, not the authors' code. Its CKO-LQR packet-loss advantage did not reproduce
  (see [Base paper, side by side](#base-paper-side-by-side)).

## 👥 Authors

| Name | Role | Profile |
|---|---|---|
| **Haripriyan R** | Author | [@haripriyanr](https://github.com/haripriyanr) |
| **R S Mohammed Yaseen** | Author | [@rsyaseen-git](https://github.com/rsyaseen-git) |
| **Spandan** | Author | [@spandandas9375-sketch](https://github.com/spandandas9375-sketch) |
| **Prof. Raju Patel** | Supervisor | School of Electronics Engineering, VIT Chennai |

## 📄 Citation

```bibtex
@misc{bmg_cacc_2026,
  title  = {Bounded-Manoeuvre Innovation Gating for Cooperative Adaptive Cruise Control
            Under Joint V2V and Radar Faults},
  author = {Haripriyan R and R S Mohammed Yaseen and Spandan and Raju Patel},
  year   = {2026},
  note   = {School of Electronics Engineering, Vellore Institute of Technology, Chennai},
  url    = {https://github.com/haripriyanr/bmg-cacc-platoon}
}
```

## 📚 Key references

The paper cites 21 works; they and a few more are listed, with where each was checked, in
[docs/references_verified.md](docs/references_verified.md). The ones this work builds on or competes with:

| Role | Reference |
|---|---|
| Base paper (re-implemented as C4) | N. Murugan and M. R. Mohamed Ismail, "An efficient coordinated observer LQR control in a platoon of vehicles for faster settling under disturbances," *World Electric Vehicle Journal*, 16(1), 28, 2025. [doi:10.3390/wevj16010028](https://doi.org/10.3390/wevj16010028) |
| CACC loop (C3, FG, BMG) | J. Ploeg *et al.*, "Design and experimental evaluation of cooperative adaptive cruise control," *Proc. IEEE ITSC*, 2011, pp. 260–265. [doi:10.1109/ITSC.2011.6082981](https://doi.org/10.1109/ITSC.2011.6082981) |
| Degradation under V2V loss | J. Ploeg *et al.*, "Graceful degradation of cooperative adaptive cruise control," *IEEE T-ITS*, 16(1), 488–497, 2015. [doi:10.1109/TITS.2014.2349498](https://doi.org/10.1109/TITS.2014.2349498) |
| Loss-adaptive headway (C5) | A. Alsuhaim *et al.*, "Adapting time headway in cooperative adaptive cruise control to network reliability," *IEEE TVT*, 70(12), 12691–12702, 2021. [doi:10.1109/TVT.2021.3119620](https://doi.org/10.1109/TVT.2021.3119620) |
| Joint V2V + radar loss | H. Rezaee *et al.*, "Cooperative adaptive cruise control in the presence of communication and radar stochastic data loss," *IEEE T-ITS*, 25(6), 4964–4976, 2024. [doi:10.1109/TITS.2023.3335310](https://doi.org/10.1109/TITS.2023.3335310) |
| V2V + radar failure handling | Y.-H. Zhang *et al.*, "Fail-degraded control method for vehicle platoons considering V2V communication and radar failures," *World Electric Vehicle Journal*, 17(10), 499, 2026. [doi:10.3390/wevj17100499](https://doi.org/10.3390/wevj17100499) |
| Gating, manoeuvre filters (AQ) | Y. Bar-Shalom, X. R. Li and T. Kirubarajan, *Estimation with Applications to Tracking and Navigation*, Wiley, 2001. |
| IMM baseline | H. A. P. Blom and Y. Bar-Shalom, "The interacting multiple model algorithm for systems with Markovian switching coefficients," *IEEE TAC*, 33(8), 780–783, 1988. [doi:10.1109/9.1299](https://doi.org/10.1109/9.1299) |

## License

- **Code and result tables:** [MIT](LICENSE)
- **Figures and diagrams:** © 2026–2027 the authors, all rights reserved. Please ask before reusing them.

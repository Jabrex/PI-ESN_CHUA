# Task 1 – Chua simulation and verification: numerical summary

Parameters: α = 15.6, β_C = 28.0, m0 = −8/7, m1 = −5/7; thesis step dt = 0.01. Time unit tau (dimensionless). The reference for solver accuracy is the exact solution of the piecewise-linear system (matrix exponentials inside each linear region, breakpoint crossings located by root finding), which has no step-size error.

## Checks

Each criterion is written in `chua_verification.py` (`build_checks`) and was fixed before the first full run, with one exception: the independence guard of 2c was added after that run, whose statistics start points turned out not to be independent (they lay on one orbit; see `orbit_points`). Result: **23 PASS, 0 FAIL**.

| check | measured | criterion | result |
|:---|:---|:---|:---|
| 1. RK4 order, window inside one linear region | 4.00 to 4.02 | every halving within 4 ± 0.1 | PASS |
| 1. breakpoint-aware RK4 order, attractor ensemble | 3.99 to 4.03 | every halving within 4 ± 0.15 | PASS |
| 1. plain RK4 order, attractor ensemble (kink-limited) | mean 2.04 (1.86 to 2.21) | mean within 2 ± 0.3 | PASS |
| 2b. exact reference against itself (scan h/2 vs h), median error at t = 10 | 1.33e-12 | < 1e-09 | PASS |
| 2b. DOP853 (1e-12) vs exact, median error at t = 10 | 1.96e-09 | < 1e-06 | PASS |
| 2b. RK4 (dt = 0.01) vs exact, median error at t = 1 | 1.40e-05 | < 0.001 | PASS |
| 2b. error growth rate implied by horizon vs accuracy, RK4 ladder | 0.421 (λ1 = 0.432) | within 20 % of λ1 (exact flow) | PASS |
| 2b. error growth rate implied by horizon vs accuracy, DOP853 ladder | 0.447 (λ1 = 0.432) | within 20 % of λ1 (exact flow) | PASS |
| 2c. samples are independent: SE of std x, exact / RK4 dt=0.01 | 1.25 | between 0.5 and 2 | PASS |
| 2c. statistics of RK4 dt=0.01 vs exact, largest |z| of 6 statistics | 0.83 (zero_crossings_per_tau) | < 3.5 | PASS |
| 2c. statistics of DOP853 rtol=1e-10 vs exact, largest |z| of 6 statistics | 0.97 (P_inner) | < 3.5 | PASS |
| 3. λ1 > 0 (exact flow) | 0.4317 ± 0.0006 (λ1 / SE = 675) | λ1 / SE > 10 | PASS |
| 3. λ1 > 0 (RK4 dt = 0.01) | 0.4351 ± 0.0007 (λ1 / SE = 664) | λ1 / SE > 10 | PASS |
| 3. λ2 = 0, the flow direction (exact flow) | -0.00001 ± 0.00002 | |λ2| ≤ 3 SE | PASS |
| 3. Σλ = ⟨tr J⟩ (exact flow), largest deviation over initial conditions | 5.8e-12 | < 1e-9 | PASS |
| 3. Σλ = ⟨tr J⟩ (RK4 dt = 0.01), largest deviation over initial conditions | 5.2e-04 | < 2e-3 | PASS |
| 3. λ1: RK4 dt = 0.01 against the exact flow | Δ = +0.0034 (z = +3.7) | |Δ| ≤ max(3 SE, 2 % of |λ|) | PASS |
| 3. λ3: RK4 dt = 0.01 against the exact flow | Δ = -0.0002 (z = -0.1) | |Δ| ≤ max(3 SE, 2 % of |λ|) | PASS |
| 3. λ2 at RK4 dt = 0.01 | -0.0040 ± 0.0002 | |λ2| < 0.01 | PASS |
| 3. two-trajectory λ1 against tangent λ1 (RK4 dt = 0.01), largest difference | 8.3e-07 | < 1e-4 | PASS |
| 3. exponents independent of the QR interval (0.01 / 0.2 / 1 tau) | 8.8e-14 | < 1e-8 | PASS |
| symmetry: RK4 trajectories from X0 and −X0 are exact mirrors | 0.0e+00 | = 0 | PASS |
| basin: all start points of chua.simulate_batch (X0 ± 0.3) stay bounded | 1.0000 | = 1 | PASS |

## 1. RK4 convergence against the exact solution

Order = log2(error(h) / error(h/2)). Order 4 inside one linear region; order 2 on the attractor, because f(x) has a kink at |x| = 1 and a step that straddles it loses accuracy; the breakpoint-aware RK4 (comparison only) restores order 4, which identifies the kink as the cause. On the single-crossing window the order is erratic, because the error depends on where the kink falls inside the step; the ensemble median is the measurement.

| case | dt | error (median) | order | ‖y_h − y_h/2‖ | order (reference-free) |
|:---|---:|---:|---:|---:|---:|
| smooth (no crossing) | 0.04 | 2.976e-05 | – | 2.792e-05 | – |
| smooth (no crossing) | 0.02 | 1.835e-06 | 4.02 | 1.721e-06 | 4.02 |
| smooth (no crossing) | 0.01 | 1.137e-07 | 4.01 | 1.066e-07 | 4.01 |
| smooth (no crossing) | 0.005 | 7.070e-09 | 4.01 | 6.629e-09 | 4.01 |
| smooth (no crossing) | 0.0025 | 4.407e-10 | 4.00 | 4.132e-10 | 4.00 |
| smooth (no crossing) | 0.00125 | 2.751e-11 | 4.00 | 2.579e-11 | 4.00 |
| smooth (no crossing) | 0.000625 | 1.717e-12 | 4.00 | – | – |
| single crossing | 0.04 | 4.512e-04 | – | 6.614e-04 | – |
| single crossing | 0.02 | 2.102e-04 | 1.10 | 2.754e-04 | 1.26 |
| single crossing | 0.01 | 6.514e-05 | 1.69 | 1.273e-04 | 1.11 |
| single crossing | 0.005 | 6.219e-05 | 0.07 | 6.263e-05 | 1.02 |
| single crossing | 0.0025 | 4.410e-07 | 7.14 | 2.252e-07 | 8.12 |
| single crossing | 0.00125 | 2.158e-07 | 1.03 | 1.127e-07 | 1.00 |
| single crossing | 0.000625 | 1.031e-07 | 1.07 | – | – |
| ensemble (N=256) | 0.04 | 1.359e-03 | – | 1.644e-03 | – |
| ensemble (N=256) | 0.02 | 2.933e-04 | 2.21 | 3.494e-04 | 2.23 |
| ensemble (N=256) | 0.01 | 7.202e-05 | 2.03 | 8.245e-05 | 2.08 |
| ensemble (N=256) | 0.005 | 1.989e-05 | 1.86 | 1.998e-05 | 2.04 |
| ensemble (N=256) | 0.0025 | 4.720e-06 | 2.08 | 4.657e-06 | 2.10 |
| ensemble (N=256) | 0.00125 | 1.191e-06 | 1.99 | 1.321e-06 | 1.82 |
| ensemble (N=256) | 0.000625 | 2.841e-07 | 2.07 | – | – |
| ensemble (N=256), breakpoint-aware RK4 | 0.04 | 9.852e-05 | – | 9.244e-05 | – |
| ensemble (N=256), breakpoint-aware RK4 | 0.02 | 6.019e-06 | 4.03 | 5.640e-06 | 4.03 |
| ensemble (N=256), breakpoint-aware RK4 | 0.01 | 3.771e-07 | 4.00 | 3.536e-07 | 4.00 |
| ensemble (N=256), breakpoint-aware RK4 | 0.005 | 2.372e-08 | 3.99 | 2.223e-08 | 3.99 |
| ensemble (N=256), breakpoint-aware RK4 | 0.0025 | 1.495e-09 | 3.99 | 1.401e-09 | 3.99 |
| ensemble (N=256), breakpoint-aware RK4 | 0.00125 | 9.400e-11 | 3.99 | 8.810e-11 | 3.99 |
| ensemble (N=256), breakpoint-aware RK4 | 0.000625 | 5.875e-12 | 4.00 | – | – |

## 2a. One trajectory, 100 tau: RK4 (dt = 0.01), DOP853 (rtol = 1e-12), exact

| comparison | t = 1 | t = 10 | t = 20 | horizon (tau) |
|:---|---:|---:|---:|---:|
| RK4 − DOP853 | 1.54e-07 | 1.18e-03 | 4.88e-01 | 15.2 |
| RK4 − exact | 1.54e-07 | 1.18e-03 | 4.88e-01 | 15.2 |
| RK4(dt/2) − exact | 9.51e-09 | 3.69e-03 | 4.21e+00 | 12.4 |
| DOP853 − exact | 1.85e-12 | 1.99e-10 | 2.30e-07 | 53.5 |
| exact(h) − exact(h/2) | 5.60e-15 | 2.46e-12 | 2.12e-09 | 57.3 |

Start point [-1.599205, -0.120248, 1.150661]; 100 breakpoint crossings in 100 tau; DOP853 used 60749 right-hand-side calls, RK4 40000. Horizon = first time the difference exceeds 0.1. Separation after the horizon is the expected behaviour of a chaotic system, not a solver fault. One trajectory is an illustration only: the error injected at a breakpoint crossing depends on where the crossing falls inside the step, so on a single trajectory a smaller step can even separate earlier. Section 2b is the measurement.

## 2b. Solver ensemble: 200 independent start points on the attractor, 100 tau each

Errors are ‖solver − exact‖₂, medians over the ensemble. `reached` is the fraction of start points whose error passed the horizon threshold inside the window. `growth rate` is the slope of the ensemble mean of ln(error) while the error is small; expect λ1 or somewhat above it, because new error keeps being injected while the old error grows and the window is finite. `worst error` and `shortest` expose outliers: the adaptive step control of DOP853 does not bound the error at the kink, and on some start points a single breakpoint crossing injects an error far above the tolerance, which shortens that horizon.

| solver | setting | RHS calls / tau | error t = 1 | error t = 10 | worst error t = 10 | horizon median | 10 % | 90 % | shortest | reached | growth rate |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RK4 | dt = 0.04 | 100 | 1.92e-04 | 6.08e-02 | 6.61e+00 | 9.9 | 5.7 | 16.2 | 1.8 | 1.00 | – |
| RK4 | dt = 0.02 | 200 | 6.07e-05 | 1.69e-02 | 5.97e+00 | 13.0 | 8.1 | 20.0 | 2.1 | 1.00 | – |
| RK4 | dt = 0.01 | 400 | 1.40e-05 | 4.03e-03 | 1.19e+00 | 16.8 | 10.8 | 22.8 | 6.3 | 1.00 | 0.687 |
| RK4 | dt = 0.005 | 800 | 3.59e-06 | 9.75e-04 | 5.36e-01 | 20.5 | 12.6 | 26.8 | 7.3 | 1.00 | 0.596 |
| RK4 | dt = 0.0025 | 1600 | 9.44e-07 | 2.49e-04 | 2.18e-01 | 23.5 | 16.3 | 30.4 | 7.6 | 1.00 | 0.528 |
| DOP853 | rtol = atol = 1e-06 | 174 | 4.20e-06 | 1.11e-03 | 8.85e-01 | 19.0 | 11.7 | 26.8 | 7.2 | 1.00 | 0.543 |
| DOP853 | rtol = atol = 1e-08 | 273 | 4.33e-08 | 1.97e-05 | 9.32e-03 | 30.3 | 21.6 | 38.1 | 12.0 | 1.00 | 0.461 |
| DOP853 | rtol = atol = 1e-10 | 410 | 5.45e-10 | 1.78e-07 | 8.42e-04 | 40.3 | 29.6 | 49.2 | 19.2 | 1.00 | 0.454 |
| DOP853 | rtol = atol = 1e-12 | 607 | 4.89e-12 | 1.96e-09 | 3.20e-05 | 50.5 | 38.3 | 61.7 | 27.0 | 1.00 | 0.444 |
| DOP853 | rtol = atol = 1e-13 | 728 | 4.77e-13 | 2.49e-10 | 3.09e-06 | 54.4 | 42.8 | 67.0 | 32.3 | 1.00 | 0.436 |
| exact | scan h/2 vs h (self-check) | – | 6.97e-15 | 1.33e-12 | 5.23e-10 | 66.6 | 55.2 | 82.1 | 44.3 | 1.00 | 0.433 |

Growth rate implied by fitting mean horizons against log initial accuracy (RK4: 0.421 / tau from 5 settings; DOP853: 0.447 / tau from 5 settings). The markers show median horizons. λ1 of the exact flow is 0.4317 / tau, i.e. ln(10) / λ1 = 5.33 tau of agreement per decade of accuracy. Exact reference: 18368 breakpoint crossings, 0 of them grazing double crossings resolved by the extremum search. The reference itself is limited by round-off (last row): horizons close to that row are a ceiling of double precision, not of the solver.

### Paired RK4 and DOP853 trajectories

For the same 200 starting states, the direct Euclidean distance uses all three state components of RK4 (dt = 0.01) and DOP853 (rtol = atol = 1e-12) on the common 0.04 tau observation grid from 0 to 100 tau. The first passage requires a sample strictly greater than the threshold. Linear interpolation estimates the threshold boundary between that sample and the preceding sample. A brief excursion between samples can be missed. A trajectory with no strict exceedance by the last sample is right-censored. The sample median averages the two middle observations for even sample sizes and is left blank if a middle observation is censored. The median curve is computed across trajectories at each time. Its first passage is computed from that curve and can occur at a different time from the median of the individual passages.

| threshold | reached | censored | median first sample (tau) | median interpolated passage (tau) | median curve first sample (tau) | median curve interpolated passage (tau) |
|---:|:---|:---|---:|---:|---:|---:|
| 1e-06 | 200 | 0 | 0.640 | 0.605 | 0.640 | 0.629 |
| 0.001 | 200 | 0 | 6.020 | 6.001 | 6.520 | 6.505 |
| 0.1 | 200 | 0 | 16.680 | 16.648 | 17.840 | 17.810 |

## 2c. Invariant statistics: 32 trajectories × 10000 tau per solver

x sampled every 0.04 tau. mean ± SE across the independent trajectories. P(inner) = fraction of time with |x| ≤ 1; crossings are counted on the sampled grid; ACF at chip lag = autocorrelation of x at 0.6 tau.

| solver | ⟨x⟩ | std x | P(inner) | breakpoint crossings / tau | zero crossings / tau | ACF at chip lag | max abs x |
|:---|:---|:---|:---|:---|:---|:---|:---|
| exact | +0.0020 ± 0.0022 | 1.4188 ± 0.0002 | 0.2494 ± 0.0004 | 0.9198 ± 0.0008 | 0.2915 ± 0.0006 | 0.6930 ± 0.0002 | 2.2631 ± 0.0000 |
| RK4 dt=0.04 | -0.0010 ± 0.0027 | 1.4197 ± 0.0002 | 0.2479 ± 0.0003 | 0.9154 ± 0.0009 | 0.2887 ± 0.0006 | 0.6944 ± 0.0003 | 2.2632 ± 0.0000 |
| RK4 dt=0.02 | -0.0006 ± 0.0024 | 1.4194 ± 0.0002 | 0.2486 ± 0.0003 | 0.9186 ± 0.0009 | 0.2899 ± 0.0006 | 0.6935 ± 0.0002 | 2.2631 ± 0.0000 |
| RK4 dt=0.01 | +0.0016 ± 0.0025 | 1.4189 ± 0.0002 | 0.2492 ± 0.0002 | 0.9203 ± 0.0005 | 0.2922 ± 0.0005 | 0.6929 ± 0.0002 | 2.2631 ± 0.0000 |
| RK4 dt=0.005 | +0.0003 ± 0.0027 | 1.4192 ± 0.0001 | 0.2487 ± 0.0002 | 0.9184 ± 0.0006 | 0.2911 ± 0.0004 | 0.6934 ± 0.0002 | 2.2631 ± 0.0000 |
| DOP853 rtol=1e-10 | +0.0021 ± 0.0023 | 1.4191 ± 0.0002 | 0.2489 ± 0.0003 | 0.9193 ± 0.0008 | 0.2915 ± 0.0005 | 0.6930 ± 0.0003 | 2.2631 ± 0.0000 |

z-scores against the exact solution (difference / combined SE; |z| < 2 is ordinary scatter, and with this many comparisons a single |z| near 2.5 is still expected by chance):

| solver | ⟨x⟩ | std x | P(inner) | breakpoint crossings / tau | zero crossings / tau | ACF at chip lag |
|:---|---:|---:|---:|---:|---:|---:|
| RK4 dt=0.04 | -0.87 | +3.15 | -3.07 | -3.52 | -3.48 | +3.55 |
| RK4 dt=0.02 | -0.79 | +2.04 | -1.60 | -1.02 | -2.08 | +1.56 |
| RK4 dt=0.01 | -0.10 | +0.41 | -0.32 | +0.43 | +0.83 | -0.06 |
| RK4 dt=0.005 | -0.48 | +1.31 | -1.60 | -1.43 | -0.69 | +1.52 |
| DOP853 rtol=1e-10 | +0.06 | +0.81 | -0.97 | -0.49 | -0.05 | +0.13 |

Largest |z| per solver: RK4 dt=0.04: 3.55; RK4 dt=0.02: 2.08; RK4 dt=0.01: 0.83; RK4 dt=0.005: 1.60; DOP853 rtol=1e-10: 0.97. A solver setting whose statistics are biased shows several |z| above 3 at once.

## 3. Lyapunov exponents (1/tau)

Pooled over the initial conditions:

| method | size | λ1 ± SE | λ2 ± SE | λ3 ± SE | Σλ | ⟨tr J⟩ | D_KY ± SE | z(λ1) | z(λ2) | z(λ3) |
|:---|:---|:---|:---|:---|---:|---:|:---|---:|---:|---:|
| exact flow | 64 × 10000 tau | +0.4317 ± 0.0006 | -0.00001 ± 0.00002 | -4.2218 ± 0.0012 | -3.7901 | -3.7901 | 2.1023 ± 0.0002 | – | – | – |
| RK4 dt=0.04 | 64 × 10000 tau | +0.4389 ± 0.0006 | -0.00416 ± 0.00024 | -4.2360 ± 0.0011 | -3.8013 | -3.8004 | 2.1026 ± 0.0002 | +8.0 | -17.0 | -8.7 |
| RK4 dt=0.02 | 64 × 10000 tau | +0.4369 ± 0.0006 | -0.00103 ± 0.00025 | -4.2301 ± 0.0011 | -3.7943 | -3.7942 | 2.1030 ± 0.0002 | +5.7 | -4.0 | -5.2 |
| RK4 dt=0.01 | 64 × 10000 tau | +0.4351 ± 0.0007 | -0.00400 ± 0.00017 | -4.2220 ± 0.0011 | -3.7910 | -3.7909 | 2.1021 ± 0.0002 | +3.7 | -23.5 | -0.1 |
| RK4 dt=0.005 | 64 × 10000 tau | +0.4325 ± 0.0006 | -0.00156 ± 0.00015 | -4.2224 ± 0.0011 | -3.7915 | -3.7915 | 2.1021 ± 0.0002 | +0.9 | -10.4 | -0.4 |
| RK4 dt=0.0025 | 64 × 10000 tau | +0.4312 ± 0.0006 | -0.00047 ± 0.00009 | -4.2231 ± 0.0012 | -3.7923 | -3.7923 | 2.1020 ± 0.0002 | -0.5 | -5.0 | -0.8 |

First 8 initial conditions, exact flow and RK4 dt = 0.01 (block SE = standard error from 10 time blocks of that one trajectory):

| method | initial condition | (x0, y0, z0) | λ1 ± block SE | λ1 (two-trajectory) | λ2 | λ3 | Σλ | ⟨tr J⟩ | D_KY |
|:---|:---|:---|:---|---:|---:|---:|---:|---:|---:|
| exact flow | canonical | (0.7, 0, 0) | 0.4233 ± 0.0038 | – | -0.0006 | -4.2262 | -3.8036 | -3.8036 | 2.1000 |
| exact flow | near origin | (0.001, 0, 0) | 0.4377 ± 0.0028 | – | +0.0002 | -4.2148 | -3.7770 | -3.7770 | 2.1039 |
| exact flow | near P+ | (1.501, 0, -1.5) | 0.4368 ± 0.0044 | – | -0.0001 | -4.2237 | -3.7870 | -3.7870 | 2.1034 |
| exact flow | random-1 | (-0.6421, 0.2798, -0.0655) | 0.4248 ± 0.0059 | – | +0.0001 | -4.2241 | -3.7992 | -3.7992 | 2.1006 |
| exact flow | random-2 | (-0.259, -0.2902, 0.581) | 0.4398 ± 0.0070 | – | -0.0000 | -4.2127 | -3.7729 | -3.7729 | 2.1044 |
| exact flow | random-3 | (0.8103, -0.6453, 0.3056) | 0.4390 ± 0.0054 | – | -0.0002 | -4.2127 | -3.7739 | -3.7739 | 2.1042 |
| exact flow | random-4 | (0.2717, 0.5055, 0.0303) | 0.4329 ± 0.0041 | – | -0.0000 | -4.2127 | -3.7798 | -3.7798 | 2.1028 |
| exact flow | random-5 | (0.6518, -0.1032, -0.3224) | 0.4233 ± 0.0049 | – | -0.0000 | -4.2278 | -3.8045 | -3.8045 | 2.1001 |
| RK4 dt=0.01 | canonical | (0.7, 0, 0) | 0.4400 ± 0.0033 | 0.4400 | -0.0043 | -4.2338 | -3.7982 | -3.7981 | 2.1029 |
| RK4 dt=0.01 | near origin | (0.001, 0, 0) | 0.4335 ± 0.0033 | 0.4335 | -0.0057 | -4.2179 | -3.7902 | -3.7900 | 2.1014 |
| RK4 dt=0.01 | near P+ | (1.501, 0, -1.5) | 0.4394 ± 0.0051 | 0.4394 | -0.0046 | -4.2110 | -3.7762 | -3.7761 | 2.1033 |
| RK4 dt=0.01 | random-1 | (-0.6421, 0.2798, -0.0655) | 0.4352 ± 0.0052 | 0.4352 | -0.0042 | -4.2258 | -3.7948 | -3.7946 | 2.1020 |
| RK4 dt=0.01 | random-2 | (-0.259, -0.2902, 0.581) | 0.4407 ± 0.0029 | 0.4407 | -0.0053 | -4.2096 | -3.7742 | -3.7744 | 2.1034 |
| RK4 dt=0.01 | random-3 | (0.8103, -0.6453, 0.3056) | 0.4325 ± 0.0054 | 0.4325 | -0.0026 | -4.2160 | -3.7861 | -3.7860 | 2.1020 |
| RK4 dt=0.01 | random-4 | (0.2717, 0.5055, 0.0303) | 0.4346 ± 0.0053 | 0.4346 | -0.0023 | -4.2026 | -3.7704 | -3.7705 | 2.1029 |
| RK4 dt=0.01 | random-5 | (0.6518, -0.1032, -0.3224) | 0.4373 ± 0.0050 | 0.4373 | -0.0036 | -4.2179 | -3.7841 | -3.7840 | 2.1028 |

Algorithm variants on the same 8 trajectories (2000 tau, RK4 dt = 0.01):

| variant | max abs Δλ vs baseline | max abs (two-trajectory λ1 − tangent λ1) |
|:---|---:|---:|
| baseline: QR every 0.2 tau, d0 = 1e-8 | 0.0e+00 | 4.1e-07 |
| QR every 0.01 tau | 8.8e-14 | – |
| QR every 1 tau | 1.2e-14 | – |
| d0 = 1e-6 | 0.0e+00 | 6.3e-08 |
| d0 = 1e-10 | 0.0e+00 | 3.6e-05 |

- Timeline per initial condition: 200 tau transient, 50 tau tangent alignment (both discarded), then 10000 tau measured. SE = std across the independent initial conditions / sqrt(n). z = difference from the exact flow in units of the combined SE.
- Step-size bias at the thesis step dt = 0.01, against the exact flow: λ1 +0.0034 (+0.8 % of |λ1|), λ3 -0.0002 (-0.01 % of |λ3|), λ2 = -0.0040 instead of 0. The RK4 map is not a flow, so its middle exponent need not vanish. A likely source of these biases, not isolated here, is the Jacobian of RK4 steps that straddle a breakpoint. The biases are not monotone at coarse steps and shrink as dt → 0 (table above). The exact-flow row is the value to quote.
- Exact flow: 588941 breakpoint crossings, of which 43 grazing double crossings were resolved by the extremum search.
- Symmetry: RK4 trajectories from X0 and −X0 over 50 tau, max |s + s_mirror| = 0.0e+00 (exact mirror), hence no mirror pair among the initial conditions.
- Basin of attraction: 24 random candidates from [−1, 1]³ were rejected (escape to infinity). Bounded fraction: 1.0000 for the chua.simulate_batch box X0 ± 0.3, 0.6800 for [−1, 1]³ (n = 2000, 200 tau).

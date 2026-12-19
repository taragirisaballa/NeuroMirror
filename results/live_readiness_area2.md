# Live-readiness report: Wiener filter

Dataset: Area2_Bump (DANDI 000127): monkey reaching, somatosensory area 2, hand velocity. 49 units, 111,172 bins of 20 ms, trained on 272 trials, scored on 92 (active 0.642, passive 0.271). Score: velocity R2, mean of active and passive trials; 95% CIs from a paired bootstrap over test trials.

| Check | Result | Details |
|---|---|---|
| Live output matches offline | **pass** | every bin identical in every check |
| Keeps up in real time | **pass** | p99 bin closed to decoded 10.00 ms at 1x (budget: one 20 ms bin) |
| Better than chance | **pass** | R2 0.456 (0.386 to 0.503); 0 is predicting the mean |
| Holds up under stress | **flag** | top 5 units die at 60 s: large loss, top 10 units die at 60 s: large loss, top 20 units die at 60 s: large loss, 50% of spikes missed: large loss, false spikes 2 Hz: large loss, false spikes 5 Hz: large loss, false spikes 10 Hz: large loss, 5 merged unit pairs: small loss, 10 merged unit pairs: large loss, 20 merged unit pairs: large loss, rate drift, sd 0.25: small loss, rate drift, sd 0.5: large loss, rate drift, sd 1: large loss, jitter 20 ms: small loss, packet loss 20%, 50 ms bursts: small loss |

## Live vs offline

| Check | Bins | Different | Largest difference |
|---|---|---|---|
| 1 ms packets == offline | 111,172 | 0 | 0.0e+00 |
| 50 ms packets == offline | 111,172 | 0 | 0.0e+00 |
| real LSL at 10x == offline | 111,172 | 0 | 0.0e+00 |
| real LSL at 10x with 5% packet loss == offline (found 6,524 incomplete bins, same as offline: yes) | 111,172 | 0 | 0.0e+00 |
| real LSL at 1x == offline | 15,000 | 0 | 0.0e+00 |

## Accuracy under stress

Clean R2: 0.456 (0.386 to 0.503). Gaps are paired against clean.

| Condition | R2 | Gap (95% CI) | Verdict |
|---|---|---|---|
| top 5 units die at 60 s | 0.091 | -0.366 (-0.442 to -0.303) | large loss |
| top 10 units die at 60 s | -0.466 | -0.922 (-1.095 to -0.782) | large loss |
| top 20 units die at 60 s | -0.188 | -0.645 (-0.737 to -0.564) | large loss |
| 10% of spikes missed | 0.444 | -0.012 (-0.029 to +0.007) | no loss |
| 30% of spikes missed | 0.424 | -0.032 (-0.064 to +0.005) | no loss |
| 50% of spikes missed | 0.354 | -0.103 (-0.148 to -0.048) | large loss |
| false spikes 2 Hz | 0.242 | -0.214 (-0.283 to -0.160) | large loss |
| false spikes 5 Hz | -0.079 | -0.536 (-0.745 to -0.400) | large loss |
| false spikes 10 Hz | -0.718 | -1.175 (-1.502 to -0.957) | large loss |
| 5 merged unit pairs | 0.412 | -0.044 (-0.078 to -0.015) | small loss |
| 10 merged unit pairs | 0.155 | -0.301 (-0.379 to -0.245) | large loss |
| 20 merged unit pairs | -0.192 | -0.649 (-0.816 to -0.515) | large loss |
| rate drift, sd 0.25 | 0.416 | -0.040 (-0.065 to -0.019) | small loss |
| rate drift, sd 0.5 | 0.340 | -0.117 (-0.166 to -0.079) | large loss |
| rate drift, sd 1 | -0.249 | -0.705 (-1.025 to -0.489) | large loss |
| jitter 2 ms | 0.452 | -0.005 (-0.010 to -0.000) | no loss |
| jitter 5 ms | 0.453 | -0.004 (-0.012 to +0.003) | no loss |
| jitter 20 ms | 0.432 | -0.025 (-0.039 to -0.011) | small loss |
| packet loss 1%, 50 ms bursts | 0.454 | -0.003 (-0.006 to +0.000) | no loss |
| packet loss 5%, 50 ms bursts | 0.443 | -0.013 (-0.033 to +0.008) | no loss |
| packet loss 20%, 50 ms bursts | 0.413 | -0.043 (-0.072 to -0.013) | small loss |

## Latency over real LSL at 1x

Every decoder runs on each bin as it closes, so these times cover all of them together.

| Stage | median | p99 | max |
|---|---|---|---|
| transport | 0.68 ms | 4.01 ms | 234.9 ms |
| binning and decoding | 0.86 ms | 4.54 ms | 675.5 ms |
| bin closed to decoded | 1.65 ms | 10.00 ms | 678.5 ms |

Spikes that arrived after their bin closed: 0.

## Rules

- Live vs offline: every bin's output identical, and under packet loss the same bins marked incomplete.
- Real time: p99 from a bin closing to its output under one bin width at 1x.
- Stress: no loss if the 95% CI reaches 0 or the R2 loss is under 0.01; large loss from 0.05.


# Live-readiness report: Wiener filter, hardened

Dataset: Area2_Bump (DANDI 000127): monkey reaching, somatosensory area 2, hand velocity. 49 units, 111,172 bins of 20 ms, trained on 272 trials, scored on 92 (active 0.640, passive 0.248). Score: velocity R2, mean of active and passive trials; 95% CIs from a paired bootstrap over test trials.

| Check | Result | Details |
|---|---|---|
| Live output matches offline | **pass** | every bin identical in every check |
| Keeps up in real time | **pass** | p99 bin closed to decoded 10.00 ms at 1x (budget: one 20 ms bin) |
| Better than chance | **pass** | R2 0.444 (0.365 to 0.495); 0 is predicting the mean |
| Holds up under stress | **flag** | top 5 units die at 60 s: large loss, top 10 units die at 60 s: large loss, top 20 units die at 60 s: large loss, 10% of spikes missed: small loss, 30% of spikes missed: large loss, 50% of spikes missed: large loss, false spikes 2 Hz: large loss, false spikes 5 Hz: large loss, false spikes 10 Hz: large loss, 10 merged unit pairs: large loss, 20 merged unit pairs: large loss, rate drift, sd 0.5: small loss, rate drift, sd 1: small loss, jitter 20 ms: small loss, packet loss 5%, 50 ms bursts: small loss, packet loss 20%, 50 ms bursts: small loss |

## Live vs offline

| Check | Bins | Different | Largest difference |
|---|---|---|---|
| 1 ms packets == offline | 111,172 | 0 | 0.0e+00 |
| 50 ms packets == offline | 111,172 | 0 | 0.0e+00 |
| real LSL at 10x == offline | 111,172 | 0 | 0.0e+00 |
| real LSL at 10x with 5% packet loss == offline (found 6,524 incomplete bins, same as offline: yes) | 111,172 | 0 | 0.0e+00 |
| real LSL at 1x == offline | 15,000 | 0 | 0.0e+00 |

## Accuracy under stress

Clean R2: 0.444 (0.365 to 0.495). Gaps are paired against clean.

| Condition | R2 | Gap (95% CI) | Verdict |
|---|---|---|---|
| top 5 units die at 60 s | 0.342 | -0.102 (-0.146 to -0.064) | large loss |
| top 10 units die at 60 s | 0.283 | -0.161 (-0.213 to -0.109) | large loss |
| top 20 units die at 60 s | 0.220 | -0.224 (-0.298 to -0.149) | large loss |
| 10% of spikes missed | 0.418 | -0.026 (-0.045 to -0.009) | small loss |
| 30% of spikes missed | 0.392 | -0.053 (-0.085 to -0.020) | large loss |
| 50% of spikes missed | 0.325 | -0.120 (-0.167 to -0.071) | large loss |
| false spikes 2 Hz | 0.393 | -0.051 (-0.086 to -0.013) | large loss |
| false spikes 5 Hz | 0.336 | -0.108 (-0.152 to -0.070) | large loss |
| false spikes 10 Hz | 0.269 | -0.175 (-0.226 to -0.123) | large loss |
| 5 merged unit pairs | 0.441 | -0.003 (-0.026 to +0.021) | no loss |
| 10 merged unit pairs | 0.356 | -0.088 (-0.123 to -0.057) | large loss |
| 20 merged unit pairs | 0.166 | -0.278 (-0.351 to -0.217) | large loss |
| rate drift, sd 0.25 | 0.429 | -0.015 (-0.035 to +0.006) | no loss |
| rate drift, sd 0.5 | 0.415 | -0.029 (-0.053 to -0.006) | small loss |
| rate drift, sd 1 | 0.404 | -0.040 (-0.070 to -0.013) | small loss |
| jitter 2 ms | 0.440 | -0.004 (-0.009 to +0.001) | no loss |
| jitter 5 ms | 0.444 | -0.001 (-0.010 to +0.007) | no loss |
| jitter 20 ms | 0.428 | -0.016 (-0.030 to -0.000) | small loss |
| packet loss 1%, 50 ms bursts | 0.444 | -0.001 (-0.002 to +0.001) | no loss |
| packet loss 5%, 50 ms bursts | 0.432 | -0.012 (-0.021 to -0.004) | small loss |
| packet loss 20%, 50 ms bursts | 0.403 | -0.041 (-0.077 to -0.011) | small loss |

## Latency over real LSL at 1x

Every decoder runs on each bin as it closes, so these times cover all of them together.

| Stage | median | p99 | max |
|---|---|---|---|
| transport | 0.68 ms | 4.01 ms | 234.9 ms |
| binning and decoding | 0.86 ms | 4.54 ms | 675.5 ms |
| bin closed to decoded | 1.65 ms | 10.00 ms | 678.5 ms |

Spikes that arrived after their bin closed: 0.

## Rules

- Live vs offline: every bin's output identical, and under packet loss the same bins marked incomplete.
- Real time: p99 from a bin closing to its output under one bin width at 1x.
- Stress: no loss if the 95% CI reaches 0 or the R2 loss is under 0.01; large loss from 0.05.


# Live-readiness report: Kalman filter

Dataset: Area2_Bump (DANDI 000127): monkey reaching, somatosensory area 2, hand velocity. 49 units, 111,172 bins of 20 ms, trained on 272 trials, scored on 92 (active 0.408, passive -0.024). Score: velocity R2, mean of active and passive trials; 95% CIs from a paired bootstrap over test trials.

| Check | Result | Details |
|---|---|---|
| Live output matches offline | **pass** | every bin identical in every check |
| Keeps up in real time | **pass** | p99 bin closed to decoded 10.00 ms at 1x (budget: one 20 ms bin) |
| Better than chance | **pass** | R2 0.192 (0.085 to 0.261); 0 is predicting the mean |
| Holds up under stress | **flag** | top 5 units die at 60 s: large loss, top 10 units die at 60 s: large loss, top 20 units die at 60 s: large loss, 30% of spikes missed: large loss, 50% of spikes missed: large loss, false spikes 2 Hz: large loss, false spikes 5 Hz: large loss, false spikes 10 Hz: large loss, 10 merged unit pairs: large loss, 20 merged unit pairs: large loss, rate drift, sd 0.25: large loss, rate drift, sd 0.5: large loss, rate drift, sd 1: large loss, packet loss 20%, 50 ms bursts: large loss |

## Live vs offline

| Check | Bins | Different | Largest difference |
|---|---|---|---|
| 1 ms packets == offline | 111,172 | 0 | 0.0e+00 |
| 50 ms packets == offline | 111,172 | 0 | 0.0e+00 |
| real LSL at 10x == offline | 111,172 | 0 | 0.0e+00 |
| real LSL at 10x with 5% packet loss == offline (found 6,524 incomplete bins, same as offline: yes) | 111,172 | 0 | 0.0e+00 |
| real LSL at 1x == offline | 15,000 | 0 | 0.0e+00 |

## Accuracy under stress

Clean R2: 0.192 (0.085 to 0.261). Gaps are paired against clean.

| Condition | R2 | Gap (95% CI) | Verdict |
|---|---|---|---|
| top 5 units die at 60 s | -0.310 | -0.502 (-0.621 to -0.406) | large loss |
| top 10 units die at 60 s | -1.561 | -1.753 (-2.202 to -1.432) | large loss |
| top 20 units die at 60 s | -1.396 | -1.589 (-1.974 to -1.320) | large loss |
| 10% of spikes missed | 0.183 | -0.009 (-0.033 to +0.017) | no loss |
| 30% of spikes missed | 0.119 | -0.074 (-0.117 to -0.027) | large loss |
| 50% of spikes missed | -0.063 | -0.255 (-0.328 to -0.193) | large loss |
| false spikes 2 Hz | 0.123 | -0.069 (-0.122 to -0.024) | large loss |
| false spikes 5 Hz | -0.085 | -0.277 (-0.432 to -0.164) | large loss |
| false spikes 10 Hz | -0.757 | -0.949 (-1.296 to -0.706) | large loss |
| 5 merged unit pairs | 0.187 | -0.005 (-0.031 to +0.018) | no loss |
| 10 merged unit pairs | 0.079 | -0.113 (-0.167 to -0.055) | large loss |
| 20 merged unit pairs | -0.256 | -0.448 (-0.564 to -0.350) | large loss |
| rate drift, sd 0.25 | 0.120 | -0.072 (-0.107 to -0.044) | large loss |
| rate drift, sd 0.5 | 0.027 | -0.165 (-0.224 to -0.119) | large loss |
| rate drift, sd 1 | -0.677 | -0.869 (-1.243 to -0.607) | large loss |
| jitter 2 ms | 0.193 | +0.001 (-0.001 to +0.004) | no loss |
| jitter 5 ms | 0.193 | +0.001 (-0.004 to +0.007) | no loss |
| jitter 20 ms | 0.192 | +0.000 (-0.014 to +0.016) | no loss |
| packet loss 1%, 50 ms bursts | 0.191 | -0.001 (-0.005 to +0.002) | no loss |
| packet loss 5%, 50 ms bursts | 0.170 | -0.023 (-0.055 to +0.005) | no loss |
| packet loss 20%, 50 ms bursts | 0.122 | -0.070 (-0.120 to -0.021) | large loss |

## Latency over real LSL at 1x

Every decoder runs on each bin as it closes, so these times cover all of them together.

| Stage | median | p99 | max |
|---|---|---|---|
| transport | 0.68 ms | 4.01 ms | 234.9 ms |
| binning and decoding | 0.86 ms | 4.54 ms | 675.5 ms |
| bin closed to decoded | 1.65 ms | 10.00 ms | 678.5 ms |

Spikes that arrived after their bin closed: 0.

## Rules

- Live vs offline: every bin's output identical, and under packet loss the same bins marked incomplete.
- Real time: p99 from a bin closing to its output under one bin width at 1x.
- Stress: no loss if the 95% CI reaches 0 or the R2 loss is under 0.01; large loss from 0.05.


# Live-readiness report: Kalman filter, hardened

Dataset: Area2_Bump (DANDI 000127): monkey reaching, somatosensory area 2, hand velocity. 49 units, 111,172 bins of 20 ms, trained on 272 trials, scored on 92 (active 0.412, passive -0.017). Score: velocity R2, mean of active and passive trials; 95% CIs from a paired bootstrap over test trials.

| Check | Result | Details |
|---|---|---|
| Live output matches offline | **pass** | every bin identical in every check |
| Keeps up in real time | **pass** | p99 bin closed to decoded 10.00 ms at 1x (budget: one 20 ms bin) |
| Better than chance | **pass** | R2 0.197 (0.088 to 0.267); 0 is predicting the mean |
| Holds up under stress | **flag** | top 5 units die at 60 s: large loss, top 10 units die at 60 s: large loss, top 20 units die at 60 s: large loss, 5 merged unit pairs: small loss, 10 merged unit pairs: large loss, 20 merged unit pairs: large loss, packet loss 5%, 50 ms bursts: small loss, packet loss 20%, 50 ms bursts: large loss |

## Live vs offline

| Check | Bins | Different | Largest difference |
|---|---|---|---|
| 1 ms packets == offline | 111,172 | 0 | 0.0e+00 |
| 50 ms packets == offline | 111,172 | 0 | 0.0e+00 |
| real LSL at 10x == offline | 111,172 | 0 | 0.0e+00 |
| real LSL at 10x with 5% packet loss == offline (found 6,524 incomplete bins, same as offline: yes) | 111,172 | 0 | 0.0e+00 |
| real LSL at 1x == offline | 15,000 | 0 | 0.0e+00 |

## Accuracy under stress

Clean R2: 0.197 (0.088 to 0.267). Gaps are paired against clean.

| Condition | R2 | Gap (95% CI) | Verdict |
|---|---|---|---|
| top 5 units die at 60 s | -0.021 | -0.218 (-0.267 to -0.173) | large loss |
| top 10 units die at 60 s | -0.147 | -0.345 (-0.419 to -0.278) | large loss |
| top 20 units die at 60 s | -0.244 | -0.441 (-0.558 to -0.344) | large loss |
| 10% of spikes missed | 0.188 | -0.010 (-0.032 to +0.014) | no loss |
| 30% of spikes missed | 0.177 | -0.021 (-0.053 to +0.014) | no loss |
| 50% of spikes missed | 0.142 | -0.055 (-0.107 to +0.001) | no loss |
| false spikes 2 Hz | 0.196 | -0.001 (-0.028 to +0.034) | no loss |
| false spikes 5 Hz | 0.196 | -0.001 (-0.042 to +0.052) | no loss |
| false spikes 10 Hz | 0.171 | -0.026 (-0.078 to +0.036) | no loss |
| 5 merged unit pairs | 0.185 | -0.012 (-0.025 to -0.000) | small loss |
| 10 merged unit pairs | 0.058 | -0.140 (-0.196 to -0.090) | large loss |
| 20 merged unit pairs | -0.125 | -0.322 (-0.412 to -0.243) | large loss |
| rate drift, sd 0.25 | 0.193 | -0.005 (-0.021 to +0.015) | no loss |
| rate drift, sd 0.5 | 0.177 | -0.020 (-0.046 to +0.009) | no loss |
| rate drift, sd 1 | 0.171 | -0.026 (-0.055 to +0.003) | no loss |
| jitter 2 ms | 0.199 | +0.002 (-0.001 to +0.005) | no loss |
| jitter 5 ms | 0.199 | +0.001 (-0.004 to +0.008) | no loss |
| jitter 20 ms | 0.201 | +0.004 (-0.012 to +0.022) | no loss |
| packet loss 1%, 50 ms bursts | 0.197 | -0.001 (-0.002 to +0.001) | no loss |
| packet loss 5%, 50 ms bursts | 0.175 | -0.023 (-0.043 to -0.005) | small loss |
| packet loss 20%, 50 ms bursts | 0.135 | -0.063 (-0.102 to -0.020) | large loss |

## Latency over real LSL at 1x

Every decoder runs on each bin as it closes, so these times cover all of them together.

| Stage | median | p99 | max |
|---|---|---|---|
| transport | 0.68 ms | 4.01 ms | 234.9 ms |
| binning and decoding | 0.86 ms | 4.54 ms | 675.5 ms |
| bin closed to decoded | 1.65 ms | 10.00 ms | 678.5 ms |

Spikes that arrived after their bin closed: 0.

## Rules

- Live vs offline: every bin's output identical, and under packet loss the same bins marked incomplete.
- Real time: p99 from a bin closing to its output under one bin width at 1x.
- Stress: no loss if the 95% CI reaches 0 or the R2 loss is under 0.01; large loss from 0.05.

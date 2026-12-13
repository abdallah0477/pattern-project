PREREG sha256 027188183757c50b93dd6c62c3db5390e1a0b7ddaf0c53e72ec93ddd7a01cabb

== S2 sort: LG_s vs reference LG_0
  ran LG_s: 18 units in 321s
  LG_s vs LG_0: clean 95.03 (-2.96), sit 89.15 (-5.56), stand 89.03 (-7.13), U_F1 71.93 (-13.13), U_F2 94.99 (+30.12), U_F3 80.57 (-9.89), U_F4 81.5 (-4.18), U_F5 90.58 (-4.58), lofo 83.92 (-0.33), U_F6 87.69 (-6.72), p5 60.78 (+10.50)
  McNemar ref-only/cand-only per seed: 268/41 p=5.15e-42; 251/38 p=1.16e-39; 251/51 p=6.79e-33 | latency 6.68 ms | leak-block check True
  gate: {'clean': False, 'sitstand': False, 'lat': True, 'leak': True, 'robust': False} -> reject

== S3 level-free: LG_l vs reference LG_0
  ran LG_l: 18 units in 303s
  LG_l vs LG_0: clean 98.0 (+0.01), sit 95.0 (+0.29), stand 95.95 (-0.21), U_F1 85.24 (+0.18), U_F2 66.72 (+1.85), U_F3 90.28 (-0.18), U_F4 85.65 (-0.03), U_F5 95.31 (+0.15), lofo 84.64 (+0.39), U_F6 94.44 (+0.03), p5 54.29 (+4.01)
  McNemar ref-only/cand-only per seed: 33/38 p=0.635; 29/27 p=0.894; 31/30 p=1 | latency 6.20 ms | leak-block check True
  gate: {'clean': np.True_, 'sitstand': True, 'lat': True, 'leak': True, 'robust': False} -> reject

== S4 smoothing: LG_m vs reference LG_0
  ran LG_m: 18 units in 396s
  LG_m vs LG_0: clean 97.89 (-0.10), sit 94.41 (-0.30), stand 95.67 (-0.49), U_F1 86.14 (+1.08), U_F2 66.34 (+1.47), U_F3 91.29 (+0.83), U_F4 86.21 (+0.53), U_F5 95.42 (+0.26), lofo 85.08 (+0.83), U_F6 94.68 (+0.27), p5 52.62 (+2.34)
  McNemar ref-only/cand-only per seed: 42/30 p=0.195; 32/34 p=0.902; 42/31 p=0.242 | latency 5.69 ms | leak-block check True
  gate: {'clean': np.True_, 'sitstand': True, 'lat': True, 'leak': True, 'robust': True} -> ADOPT

== S5 sensor dropout: LG_md vs reference LG_m
  ran LG_md: 18 units in 417s
  LG_md vs LG_m: clean 97.83 (-0.06), sit 94.23 (-0.18), stand 95.6 (-0.07), U_F1 86.43 (+0.29), U_F2 67.56 (+1.22), U_F3 91.03 (-0.26), U_F4 86.2 (-0.01), U_F5 95.43 (+0.01), lofo 85.33 (+0.25), U_F6 94.69 (+0.01), p5 54.85 (+2.23)
  McNemar ref-only/cand-only per seed: 29/16 p=0.0725; 29/21 p=0.322; 23/31 p=0.341 | latency 8.04 ms | leak-block check True
  gate: {'clean': np.True_, 'sitstand': True, 'lat': True, 'leak': True, 'robust': False} -> reject

== S1 NaN injection: LG_mn vs reference LG_m
  ran LG_mn: 24 units in 490s
  LG_mn vs LG_m: clean 97.97 (+0.08), sit 94.74 (+0.33), stand 95.83 (+0.16), U_F1 86.11 (-0.03), U_F2 65.59 (-0.75), U_F3 91.18 (-0.11), U_F4 86.19 (-0.02), U_F5 95.52 (+0.10), lofo 84.92 (-0.16), U_F6 94.75 (+0.07), p5 52.27 (-0.35)
  McNemar ref-only/cand-only per seed: 15/19 p=0.608; 20/26 p=0.461; 17/23 p=0.43 | latency 6.96 ms | leak-block check True
  gate: {'clean': np.True_, 'sitstand': True, 'lat': True, 'leak': True, 'robust': False} -> reject

== S6 grid on reference LG_m
  S6 inner CV (AB, training device A only): (15, 0.3): 97.42, (15, 0.5): 97.48, (31, 0.3): 97.47, (31, 0.5): 97.45 -> (15, 0.5)
  S6 inner CV (BA, training device B only): (15, 0.3): 97.45, (15, 0.5): 97.48, (31, 0.3): 97.48, (31, 0.5): 97.61 -> (31, 0.5)
  ran LG_m_cv: 18 units in 560s
  LG_m_cv vs LG_m: clean 98.03 (+0.14), sit 94.6 (+0.19), stand 96.08 (+0.41), U_F1 86.08 (-0.06), U_F2 65.22 (-1.12), U_F3 91.33 (+0.04), U_F4 86.11 (-0.10), U_F5 95.5 (+0.08), lofo 84.85 (-0.23), U_F6 94.75 (+0.07), p5 51.49 (-1.13)
  McNemar ref-only/cand-only per seed: 17/24 p=0.349; 12/22 p=0.121; 16/28 p=0.0961 | latency 10.53 ms | leak-block check True
  gate: {'clean': np.True_, 'sitstand': True, 'lat': False, 'leak': True, 'robust': True} -> reject

FINAL LGf = LG_m

== S7' colsample 0.15 on the corrected base: LG_m_cv_c15 vs LG_m_cv
  ran LG_m_cv_c15: 18 units in 421s
  LG_m_cv_c15 vs LG_m_cv: clean 97.8 (-0.23), sit 94.39 (-0.21), stand 95.55 (-0.53), U_F1 85.69 (-0.39), U_F2 71.25 (+6.03), U_F3 90.89 (-0.44), U_F4 86.24 (+0.13), U_F5 95.6 (+0.10), lofo 85.93 (+1.08), U_F6 94.65 (-0.10), p5 56.15 (+4.66)
  McNemar ref-only/cand-only per seed: 34/27 p=0.443; 44/21 p=0.00592; 32/13 p=0.00661 | latency 7.38 ms | leak-block check True
  gate: {'clean': False, 'sitstand': True, 'lat': True, 'leak': True, 'robust': True} -> reject
LGf = LG_m_cv

== F8 opened once: 30 units
| model | F8 overall | low-pass | nonlinearity | mixed windows | F8 p5 | clean reproduces |
|---|---|---|---|---|---|---|
| LG0 | 92.60 | 97.83 | 85.22 | 94.73 | 76.0 | True |
| PLG | 92.17 | 98.22 | 87.25 | 91.05 | 76.0 | True |
| C_ens | 94.40 | 97.95 | 89.38 | 95.87 | 78.4 | True |
| MIX2 | 93.79 | 98.25 | 87.26 | 95.87 | 77.4 | True |
| LGf (LG_m_cv) | 94.49 | 97.88 | 90.35 | 95.23 | 81.5 | True |

Rule: F8(LGf) 94.49 >= F8(LG0) 92.60 - 0.3 -> **ADOPT**

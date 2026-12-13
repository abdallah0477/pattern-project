== S7 colsample 0.15: LG_m_c15 vs reference LG_m
  ran LG_m_c15: 18 units in 340s
  LG_m_c15 vs LG_m: clean 97.8 (-0.09), sit 94.41 (-0.00), stand 95.57 (-0.10), U_F1 85.87 (-0.27), U_F2 70.44 (+4.10), U_F3 90.85 (-0.44), U_F4 86.14 (-0.07), U_F5 95.54 (+0.12), lofo 85.77 (+0.69), U_F6 94.65 (-0.03), p5 56.26 (+3.64)
  McNemar ref-only/cand-only per seed: 28/28 p=1; 43/28 p=0.0959; 29/24 p=0.583 | latency 9.52 ms | leak-block check True
  gate: {'clean': np.True_, 'sitstand': True, 'lat': True, 'leak': True, 'robust': True} -> ADOPT
FINAL LGf after S7 = LG_m_c15

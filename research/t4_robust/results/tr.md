PREREG sha256 f3ab39bf1921823eea939c4f2ba886176168802b837b784c8ee115c6257c61cd
clean predictions reproduce stored confirm units (MIX2, C_ens, LGf): True
alpha chosen: A->B s0: 0.462, B->A s0: 0.474, A->B s1: 0.462, B->A s1: 0.474, A->B s2: 0.462, B->A s2: 0.474

(a) switch firing, max over units: clean 0.000 %; worst F1-F5 level F4_l4 21.088 %
    per family max: F1 1.61 %, F2 0.00 %, F3 0.03 %, F4 21.09 %, F5 0.03 %
(iv) translator R^2 by class (walk, up, down, sit, stand, lay; delivered noisy 65-265): 0.424, -0.230, -0.419, -6.882, -15.254, -13.469

### Z_20: kept columns + 20 x training sd noise

| set | switch % | MIX2 | MIX2+T | C_ens | C_ens+T | LGf | LGf+T |
|---|---|---|---|---|---|---|---|
| delivered | 100.0 | 20.7 | 33.6 | 20.6 | 32.3 | 20.9 | 34.5 |
| E2 | 100.0 | 2.8 | 61.2 | 0.8 | 60.8 | 6.3 | 61.2 |
| E2ctrl | 100.0 | 2.8 | 45.2 | 0.8 | 47.1 | 6.3 | 44.0 |
| E3 | 100.0 | 4.2 | 43.9 | 3.3 | 43.6 | 8.4 | 43.9 |
| E3ctrl | 100.0 | 4.2 | 26.5 | 3.3 | 27.9 | 8.4 | 25.7 |
| E4 | 100.0 | 6.4 | 40.5 | 7.4 | 40.4 | 10.2 | 39.7 |
| E4ctrl | 100.0 | 6.4 | 22.6 | 7.4 | 23.0 | 10.2 | 22.1 |
| E5 | 100.0 | 7.5 | 34.5 | 7.4 | 33.9 | 13.4 | 34.2 |
| E5ctrl | 100.0 | 7.5 | 20.3 | 7.4 | 20.4 | 13.4 | 20.0 |
| E6 | 100.0 | 20.7 | 25.9 | 20.6 | 25.6 | 20.9 | 25.8 |
| E6ctrl | 100.0 | 20.7 | 16.5 | 20.6 | 16.3 | 20.9 | 16.5 |
MIX2+T per-class recall, delivered (leak-contaminated): 100.0, 21.3, 11.3, 42.8, 25.9, 0.6

### Z_5: kept columns + 5 x training sd noise

| set | switch % | MIX2 | MIX2+T | C_ens | C_ens+T | LGf | LGf+T |
|---|---|---|---|---|---|---|---|
| delivered | 0.5 | 32.2 | 32.1 | 30.1 | 30.0 | 33.4 | 33.3 |
| E2 | 0.2 | 13.2 | 13.4 | 5.5 | 5.7 | 19.9 | 20.0 |
| E2ctrl | 0.2 | 13.2 | 13.3 | 5.5 | 5.6 | 19.9 | 19.9 |
| E3 | 1.1 | 17.4 | 17.2 | 11.3 | 11.2 | 23.5 | 23.3 |
| E3ctrl | 1.1 | 17.4 | 17.0 | 11.3 | 11.0 | 23.5 | 22.9 |
| E4 | 0.8 | 18.7 | 18.6 | 16.4 | 16.3 | 23.4 | 23.2 |
| E4ctrl | 0.8 | 18.7 | 18.4 | 16.4 | 16.2 | 23.4 | 22.9 |
| E5 | 0.6 | 19.9 | 19.8 | 16.9 | 16.9 | 26.4 | 26.3 |
| E5ctrl | 0.6 | 19.9 | 19.7 | 16.9 | 16.8 | 26.4 | 26.1 |
| E6 | 0.5 | 32.2 | 32.1 | 30.1 | 30.1 | 33.4 | 33.3 |
| E6ctrl | 0.5 | 32.2 | 32.0 | 30.1 | 30.0 | 33.4 | 33.2 |
MIX2+T per-class recall, delivered (leak-contaminated): 10.1, 17.0, 26.1, 22.1, 24.3, 85.3

Rule: (a) switch rates False; (b) E3 MIX2+T 43.9 >= MIX2 4.2 + 10: True; (c) >= control 26.5 + 10: True -> **T stays future work**

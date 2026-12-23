# v2 results dossier: Tables A, B, C

```
TABLE A. v2 main, HotpotQA test (1,000)
run                    EM     F1   srch   gold%     EM|gold%
base_v2              33.6   48.5   1.39    43.2         42.8
imit_v2_480_s0       44.6   57.4   1.51    48.8         58.4
imit_v2_480_s1       43.0   57.0   1.67    47.7         54.5
imit_v2_480_s2       44.0   58.2   1.58    49.9         56.5
  mean ± SD        43.87 ± 0.81  57.56 ± 0.60  1.58 ± 0.08  48.80 ± 1.10  56.47 ± 1.95
tis_v2_s0            38.5   53.4   1.69    50.6         47.8
tis_v2_s1            39.8   54.7   1.70    50.8         49.4
tis_v2_s2            38.6   54.3   1.63    50.4         47.8
  mean ± SD        38.97 ± 0.72  54.14 ± 0.70  1.67 ± 0.04  50.60 ± 0.20  48.35 ± 0.92
oapl_v2_s0           47.3   61.6   2.46    63.6         57.4
oapl_v2_s1           46.6   60.1   1.89    55.5         58.6
oapl_v2_s2           45.2   59.1   1.92    54.8         55.5
  mean ± SD        46.37 ± 1.07  60.24 ± 1.26  2.09 ± 0.32  57.97 ± 4.89  57.14 ± 1.56
ggpo_v2_s0           46.5   58.9   2.38    68.9         54.6
ggpo_v2_s1           41.4   51.7   2.51    67.7         47.9
ggpo_v2_s2           45.8   59.1   1.92    53.3         53.7
  mean ± SD        44.57 ± 2.76  56.55 ± 4.22  2.27 ± 0.31  63.30 ± 8.68  52.03 ± 3.64

paired EM differences, 95% bootstrap, 4000 reps
oapl_v2 - imit_v2_480         +2.50  question-only [+1.13, +3.93]  hierarchical [+0.43, +4.63]
ggpo_v2 - imit_v2_480         +0.70  question-only [-1.07, +2.50]  hierarchical [-2.77, +3.93]
oapl_v2 - tis_v2              +7.40  question-only [+5.57, +9.27]  hierarchical [+5.23, +9.70]
ggpo_v2 - tis_v2              +5.60  question-only [+3.50, +7.70]  hierarchical [+1.97, +8.87]
imit_v2_480 - tis_v2          +4.90  question-only [+3.13, +6.67]  hierarchical [+2.67, +7.03]
oapl_v2 - ggpo_v2             +1.80  question-only [+0.20, +3.40]  hierarchical [-1.40, +5.20]

broken-question audit against base_v2 (run on the pod, where the gold answers are). Broke = empty / hit 4 searches / gold inside a longer answer / answer shorter, inside gold / other
run                Substr% Mean_Words  Cap4%  Fixed  Broke  Broke breakdown
base_v2               47.9       5.03    4.0      0      0  0 / 0 / 0 / 0 / 0
imit_v2_480_s0        51.0       2.77    5.2    136     26  4 / 0 / 3 / 2 / 17
imit_v2_480_s1        51.1       3.16   10.4    129     35  3 / 5 / 6 / 2 / 19
imit_v2_480_s2        51.7       3.06    5.5    126     22  0 / 2 / 4 / 1 / 15
  mean ± SD        51.27 ± 0.38  3.00 ± 0.21  7.03 ± 2.92  130.33 ± 5.13  27.67 ± 6.66
tis_v2_s0             50.3       4.05    8.7     70     21  1 / 3 / 4 / 2 / 11
tis_v2_s1             51.6       3.90    9.2     77     15  0 / 2 / 6 / 2 / 5
tis_v2_s2             51.8       3.99    7.8     68     18  1 / 2 / 5 / 1 / 9
  mean ± SD        51.23 ± 0.81  3.98 ± 0.07  8.57 ± 0.71  71.67 ± 4.73  18.00 ± 3.00
oapl_v2_s0            54.5       2.48   29.4    159     22  1 / 7 / 6 / 1 / 7
oapl_v2_s1            52.9       2.40   16.9    153     23  2 / 7 / 5 / 3 / 6
oapl_v2_s2            51.5       2.44   17.7    151     35  2 / 7 / 5 / 9 / 12
  mean ± SD        52.97 ± 1.50  2.44 ± 0.04  21.33 ± 7.00  154.33 ± 4.16  26.67 ± 7.23
ggpo_v2_s0            50.3       1.79   27.1    184     55  24 / 4 / 3 / 7 / 17
ggpo_v2_s1            45.1       1.53   35.2    146     68  43 / 1 / 4 / 6 / 14
ggpo_v2_s2            49.7       2.08   15.5    161     39  5 / 5 / 1 / 12 / 16
  mean ± SD        48.37 ± 2.84  1.80 ± 0.27  25.93 ± 9.90  163.67 ± 19.14  54.00 ± 14.53

TABLE B. Zero-shot 2WikiMultihopQA (1,000)
run                    EM     F1   srch   gold%     EM|gold%
base_v2              19.2   35.6   1.96    59.7         23.1
imit_v2_480_s0       39.6   48.1   2.33    73.6         46.5
imit_v2_480_s1       39.1   49.8   2.45    73.2         46.2
imit_v2_480_s2       38.5   49.0   2.29    73.1         44.6
  mean ± SD        39.07 ± 0.55  48.95 ± 0.86  2.36 ± 0.08  73.30 ± 0.26  45.75 ± 1.01
tis_v2_s0            25.9   41.2   2.35    71.6         30.2
tis_v2_s1            26.0   41.5   2.39    72.3         29.0
tis_v2_s2            24.3   41.2   2.34    70.6         28.2
  mean ± SD        25.40 ± 0.95  41.31 ± 0.16  2.36 ± 0.03  71.50 ± 0.85  29.13 ± 0.99
oapl_v2_s0           37.7   47.6   2.86    79.5         42.8
oapl_v2_s1           38.6   48.3   2.59    78.4         44.0
oapl_v2_s2           35.9   46.3   2.67    79.0         41.9
  mean ± SD        37.40 ± 1.37  47.40 ± 1.01  2.71 ± 0.14  78.97 ± 0.55  42.89 ± 1.06
ggpo_v2_s0           35.6   40.5   3.03    82.3         41.1
ggpo_v2_s1           22.8   27.5   3.40    84.1         26.8
ggpo_v2_s2           40.2   47.5   2.74    78.4         45.5
  mean ± SD        32.87 ± 9.02  38.50 ± 10.19  3.06 ± 0.33  81.60 ± 2.91  37.79 ± 9.81

paired EM differences, 95% bootstrap, 4000 reps
oapl_v2 - imit_v2_480         -1.67  question-only [-3.30, +0.03]  hierarchical [-4.13, +0.77]
oapl_v2 - tis_v2             +12.00  question-only [+9.77, +14.23]  hierarchical [+9.20, +14.97]
ggpo_v2 - imit_v2_480         -6.20  question-only [-8.07, -4.27]  hierarchical [-15.47, +1.33]
imit_v2_480 - base_v2        +19.87  question-only [+17.27, +22.47]  hierarchical [+17.07, +22.60]
tis_v2 - base_v2              +6.20  question-only [+4.20, +8.10]  hierarchical [+3.90, +8.30]
oapl_v2 - base_v2            +18.20  question-only [+15.50, +20.83]  hierarchical [+15.10, +21.27]
ggpo_v2 - base_v2            +13.67  question-only [+10.93, +16.27]  hierarchical [+4.10, +21.37]

TABLE C. Extensions, HotpotQA test (1,000)
run                    EM     F1   srch   gold%     EM|gold%
imit_v2_480_s0       44.6   57.4   1.51    48.8         58.4
imit_v2_480_s1       43.0   57.0   1.67    47.7         54.5
imit_v2_480_s2       44.0   58.2   1.58    49.9         56.5
  mean ± SD        43.87 ± 0.81  57.56 ± 0.60  1.58 ± 0.08  48.80 ± 1.10  56.47 ± 1.95
oapl_v2_s0           47.3   61.6   2.46    63.6         57.4
oapl_v2_s1           46.6   60.1   1.89    55.5         58.6
oapl_v2_s2           45.2   59.1   1.92    54.8         55.5
  mean ± SD        46.37 ± 1.07  60.24 ± 1.26  2.09 ± 0.32  57.97 ± 4.89  57.14 ± 1.56
imit_allpos_s0       43.2   56.7   1.55    48.2         56.8
imit_allpos_s1       43.2   56.3   1.51    46.7         57.0
imit_allpos_s2       42.9   55.8   1.41    45.8         58.7
  mean ± SD        43.10 ± 0.17  56.28 ± 0.44  1.49 ± 0.07  46.90 ± 1.21  57.51 ± 1.06
imit_to_oapl_s0      45.8   58.1   1.85    56.2         56.8
imit_to_oapl_s1      46.8   60.8   1.80    54.0         57.0
imit_to_oapl_s2      48.4   61.9   1.87    56.4         59.9
  mean ± SD        47.00 ± 1.31  60.25 ± 1.96  1.84 ± 0.04  55.53 ± 1.33  57.91 ± 1.75

paired EM differences, 95% bootstrap, 4000 reps
imit_allpos - imit_v2_480     -0.77  question-only [-1.97, +0.53]  hierarchical [-2.43, +1.03]
imit_allpos - oapl_v2         -3.27  question-only [-4.87, -1.67]  hierarchical [-5.33, -1.17]
imit_to_oapl - imit_v2_480    +3.13  question-only [+1.83, +4.43]  hierarchical [+1.03, +5.37]
imit_to_oapl - oapl_v2        +0.63  question-only [-0.70, +1.93]  hierarchical [-1.60, +2.93]
imit_to_oapl - imit_allpos    +3.90  question-only [+2.30, +5.50]  hierarchical [+1.67, +6.13]

imit_allpos_s0     0:34.0 60:39.7 120:43.0 180:38.7 240:42.3 300:42.3 360:43.3 420:42.3 480:42.7 | best u360 | lowest trained 38.7 at u180 | groups 1331 | 83.8 min
imit_allpos_s1     0:34.0 60:37.0 120:34.7 180:39.7 240:42.0 300:38.3 360:39.3 420:40.0 480:41.7 | best u240 | lowest trained 34.7 at u120 | groups 1331 | 84.2 min
imit_allpos_s2     0:34.0 60:35.3 120:38.3 180:40.3 240:42.7 300:44.3 360:38.0 420:42.7 480:43.3 | best u300 | lowest trained 35.3 at u60 | groups 1331 | 86.1 min
imit_to_oapl_s0    0:46.3 60:48.7 120:48.7 | best u60 | lowest trained 48.7 at u60 | groups 545 | 33.5 min
imit_to_oapl_s1    0:46.3 60:49.0 120:47.3 | best u60 | lowest trained 47.3 at u120 | groups 535 | 33.1 min
imit_to_oapl_s2    0:45.3 60:49.0 120:48.3 | best u60 | lowest trained 48.3 at u120 | groups 527 | 33.5 min

```

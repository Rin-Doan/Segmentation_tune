# Zero-shot TotalSegmentator on VerSe

397 of 374 prepared VerSe scans scored (355 subjects), 4835 ground-truth vertebrae (56 of them L6 / T13, which TotalSegmentator cannot name: left out of the level-aware numbers). Scans that failed: 0.

Input: raw prepared CT (0.7 mm, no ground-truth mask). Model: TotalSegmentator vertebrae (Dataset292), zero-shot. dice = level-aware; dice_matched = one-to-one best match (shape only); id_rate = VerSe identification (centroid within 20 mm and closest); status = how most of the vertebra was named (shift_down_1 = called the level below, e.g. C7 -> T1).

## All vertebrae

- level-aware Dice 0.866 [95 % CI 0.851, 0.879] (median 0.932)
- shape-only (matched) Dice 0.909
- identification rate 0.933 [95 % CI 0.917, 0.947]
- ASSD median 0.42 mm, HD95 median 1.21 mm
- scan foreground Dice (any vertebra) 0.785; extra predicted levels per scan 3.14

CIs: bootstrap over subjects (2000 resamples).

## By region

```
        vertebrae  dice  dice_median  dice_matched  id_rate  assd_mm_median  hd95_mm_median  correct  shift_up_1  shift_down_1  shift_2plus  missed
region                                                                                                                                             
C             710 0.896        0.902         0.896    1.000           0.445           1.400    0.999       0.000         0.001        0.000   0.000
T            2547 0.874        0.933         0.919    0.942           0.415           0.990    0.939       0.024         0.037        0.000   0.000
L            1522 0.838        0.946         0.900    0.886           0.420           0.990    0.898       0.062         0.037        0.003   0.000
```

## By level

```
       vertebrae  dice  dice_median  dice_matched  id_rate  assd_mm_median  hd95_mm_median  correct  shift_up_1  shift_down_1  shift_2plus  missed
level                                                                                                                                             
C1            87 0.894        0.899         0.894    1.000           0.441           1.212    1.000       0.000         0.000        0.000   0.000
C2            87 0.917        0.920         0.917    1.000           0.431           1.212    1.000       0.000         0.000        0.000   0.000
C3            91 0.893        0.902         0.893    1.000           0.445           1.400    1.000       0.000         0.000        0.000   0.000
C4            92 0.890        0.899         0.890    1.000           0.447           1.400    1.000       0.000         0.000        0.000   0.000
C5           101 0.885        0.896         0.885    1.000           0.447           1.212    0.990       0.000         0.010        0.000   0.000
C6           109 0.890        0.899         0.890    1.000           0.461           1.400    1.000       0.000         0.000        0.000   0.000
C7           143 0.904        0.909         0.904    1.000           0.448           1.212    1.000       0.000         0.000        0.000   0.000
T1           196 0.913        0.927         0.921    0.995           0.418           1.212    0.985       0.000         0.015        0.000   0.000
T2           213 0.906        0.928         0.921    0.981           0.415           0.990    0.981       0.000         0.019        0.000   0.000
T3           192 0.890        0.923         0.908    0.979           0.426           0.990    0.969       0.000         0.031        0.000   0.000
T4           184 0.883        0.926         0.910    0.962           0.421           0.990    0.957       0.005         0.038        0.000   0.000
T5           175 0.883        0.929         0.913    0.954           0.413           0.990    0.949       0.011         0.040        0.000   0.000
T6           170 0.865        0.928         0.909    0.947           0.406           0.990    0.929       0.012         0.059        0.000   0.000
T7           176 0.849        0.933         0.905    0.915           0.413           0.990    0.920       0.011         0.068        0.000   0.000
T8           186 0.840        0.933         0.883    0.887           0.424           0.990    0.919       0.032         0.048        0.000   0.000
T9           227 0.851        0.939         0.919    0.916           0.415           0.990    0.916       0.053         0.031        0.000   0.000
T10          262 0.856        0.942         0.935    0.912           0.410           0.990    0.908       0.053         0.038        0.000   0.000
T11          281 0.867        0.945         0.935    0.922           0.402           0.990    0.922       0.039         0.039        0.000   0.000
T12          285 0.886        0.946         0.938    0.951           0.404           0.990    0.933       0.042         0.025        0.000   0.000
L1           311 0.903        0.947         0.935    0.961           0.394           0.990    0.952       0.023         0.026        0.000   0.000
L2           310 0.883        0.946         0.907    0.939           0.403           0.990    0.945       0.013         0.042        0.000   0.000
L3           308 0.836        0.947         0.863    0.864           0.403           0.990    0.912       0.032         0.055        0.000   0.000
L4           305 0.781        0.946         0.889    0.823           0.424           1.212    0.833       0.108         0.059        0.000   0.000
L5           288 0.783        0.940         0.906    0.837           0.473           1.400    0.840       0.142         0.000        0.017   0.000
```

## By field of view (regions present in the ground truth)

```
       vertebrae  dice  dice_median  dice_matched  id_rate  assd_mm_median  hd95_mm_median  correct  shift_up_1  shift_down_1  shift_2plus  missed
fov                                                                                                                                               
C             35 0.890        0.887         0.890    1.000           0.479           1.400    1.000       0.000         0.000        0.000   0.000
C+T          847 0.893        0.906         0.901    0.991           0.444           1.400    0.987       0.000         0.013        0.000   0.000
C+T+L       1544 0.840        0.930         0.904    0.908           0.418           0.990    0.907       0.027         0.065        0.000   0.000
L            137 0.867        0.943         0.899    0.905           0.422           1.212    0.934       0.066         0.000        0.000   0.000
T             64 0.854        0.932         0.928    0.922           0.403           0.990    0.922       0.000         0.078        0.000   0.000
T+L         2724 0.876        0.940         0.917    0.936           0.410           0.990    0.938       0.043         0.017        0.002   0.000
```

## By where the scan starts (top ground-truth vertebra)

```
              vertebrae  dice  dice_median  dice_matched  id_rate  assd_mm_median  hd95_mm_median  correct  shift_up_1  shift_down_1  shift_2plus  missed
starts_at                                                                                                                                                
C (below C2)       1117 0.834        0.931         0.905    0.901           0.422           0.990    0.899       0.027         0.074        0.000   0.000
C1/C2              1309 0.881        0.911         0.901    0.970           0.437           1.212    0.969       0.009         0.022        0.000   0.000
L (below C2)        137 0.867        0.943         0.899    0.905           0.422           1.212    0.934       0.066         0.000        0.000   0.000
T (below C2)       2788 0.876        0.939         0.917    0.935           0.410           0.990    0.938       0.042         0.019        0.002   0.000
```

## 20 worst scans (level-aware Dice)

```
                        fov  top bottom  n_gt  dice  dice_matched  id_rate  n_shifted  n_missed  n_extra
scan                                                                                                    
sub-verse707            T+L  T12     L6     7 0.000         0.947    0.000          6         0        5
sub-verse635            T+L  T10     L5     8 0.019         0.931    0.000          8         0        3
sub-verse083              L   L1     L6     6 0.317         0.707    0.200          3         0        3
sub-verse507_dir-ax     T+L   T9     L5     9 0.323         0.794    0.444          6         0        2
sub-verse601            T+L   T1     L4    17 0.335         0.844    0.375         10         0        5
sub-verse113              L   L2     L6     5 0.351         0.693    0.250          2         0        3
sub-verse642_dir-sag  C+T+L   C5     L6    20 0.371         0.840    0.474         11         0        4
sub-verse525_dir-sag      L   L1     L6     6 0.389         0.580    0.200          3         0        4
sub-verse612            T+L  T12     L6     7 0.394         0.700    0.333          3         0        3
sub-verse768_dir-ax     T+L   T8     L6    11 0.421         0.851    0.500          5         0        5
sub-verse596_dir-ax       T   T2    T11    10 0.441         0.915    0.500          5         0        5
sub-verse088            T+L   T9     L5     9 0.445         0.935    0.556          5         0        5
sub-verse814          C+T+L   C7     L5    17 0.450         0.925    0.529          9         0        5
sub-gl279_dir-ax        T+L   T2     L6    17 0.476         0.800    0.500          7         0        4
sub-verse623          C+T+L   C5     L6    21 0.477         0.866    0.500          9         0        3
sub-verse636          C+T+L   C7     L5    17 0.486         0.906    0.529          8         0        4
sub-verse609            T+L  T12     L5     6 0.493         0.729    0.500          3         0        4
sub-verse604_dir-iso    T+L  T10     L6     9 0.497         0.786    0.500          3         0        4
sub-verse591_dir-iso    T+L  T10     L4     7 0.539         0.939    0.571          3         0        4
sub-verse252          C+T+L   C7     L4    17 0.553         0.840    0.647          7         0        5
```


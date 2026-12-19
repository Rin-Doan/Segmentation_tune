# Do transitional examples in training help the level model? (split check, 2026-12-17)

with = trained on experiment 3's split (transitional scans in train / val); without = trained on experiment 2's split (6 L6 in train, no T13 / 11T). Same recipe, same 37 landmark features, same test scans (see split_check.py). 4L = ground truth ends with L4 on the sacrum (12 VerSe test scans, 1 is T13; no train / val scan of either split). Key vertebrae = L6, T13, T11 + L1 of 11T, L4 of 4L.

## verse_test, gt vertebrae (67 scans)

| group | scans | with: scans all right | without: scans all right | with: key vertebrae right | without: key vertebrae right | with: vertebrae right | without: vertebrae right |
|---|---|---|---|---|---|---|---|
| normal | 30 | 23/30 (77 %) | 24/30 (80 %) | - | - | 347/387 (90 %) | 352/387 (91 %) |
| 4L | 11 | 10/11 (91 %) | 10/11 (91 %) | 10/11 (91 %) | 10/11 (91 %) | 146/151 (97 %) | 146/151 (97 %) |
| L6 | 19 | 17/19 (89 %) | 19/19 (100 %) | 19/19 (100 %) | 19/19 (100 %) | 226/234 (97 %) | 234/234 (100 %) |
| T13 | 3 | 2/3 (67 %) | 2/3 (67 %) | 2/3 (67 %) | 2/3 (67 %) | 57/63 (90 %) | 57/63 (90 %) |
| 11T | 3 | 3/3 (100 %) | 2/3 (67 %) | 6/6 (100 %) | 5/6 (83 %) | 50/50 (100 %) | 38/50 (76 %) |
| L6+11T | 1 | 0/1 (0 %) | 0/1 (0 %) | 2/3 (67 %) | 2/3 (67 %) | 6/20 (30 %) | 6/20 (30 %) |
| **transitional** | 26 | 22/26 (85 %) | 23/26 (88 %) | 29/31 (94 %) | 28/31 (90 %) | 339/367 (92 %) | 335/367 (91 %) |
| **all** | 67 | 55/67 (82 %) | 57/67 (85 %) | 39/42 (93 %) | 38/42 (90 %) | 832/905 (92 %) | 833/905 (92 %) |

Paired: right only with 2, right only without 4 (exact McNemar p = 0.688); both right 53, both wrong 8.
- right only with: sub-verse024 (normal), sub-verse636 (11T)
- right only without: sub-verse067 (normal), sub-verse505 (L6), sub-verse529 (normal), sub-verse614 (L6)

## verse_test, pipeline vertebrae (67 scans)

| group | scans | with: scans all right | without: scans all right | with: key vertebrae right | without: key vertebrae right | with: vertebrae right | without: vertebrae right |
|---|---|---|---|---|---|---|---|
| normal | 30 | 16/30 (53 %) | 18/30 (60 %) | - | - | 326/387 (84 %) | 344/387 (89 %) |
| 4L | 11 | 10/11 (91 %) | 10/11 (91 %) | 10/11 (91 %) | 10/11 (91 %) | 146/151 (97 %) | 146/151 (97 %) |
| L6 | 19 | 17/19 (89 %) | 18/19 (95 %) | 18/19 (95 %) | 18/19 (95 %) | 217/234 (93 %) | 220/234 (94 %) |
| T13 | 3 | 2/3 (67 %) | 2/3 (67 %) | 2/3 (67 %) | 2/3 (67 %) | 57/63 (90 %) | 57/63 (90 %) |
| 11T | 3 | 3/3 (100 %) | 2/3 (67 %) | 6/6 (100 %) | 5/6 (83 %) | 50/50 (100 %) | 38/50 (76 %) |
| L6+11T | 1 | 0/1 (0 %) | 0/1 (0 %) | 1/3 (33 %) | 1/3 (33 %) | 5/20 (25 %) | 5/20 (25 %) |
| **transitional** | 26 | 22/26 (85 %) | 22/26 (85 %) | 27/31 (87 %) | 26/31 (84 %) | 329/367 (90 %) | 320/367 (87 %) |
| **all** | 67 | 48/67 (72 %) | 50/67 (75 %) | 37/42 (88 %) | 36/42 (86 %) | 801/905 (89 %) | 810/905 (90 %) |

Paired: right only with 1, right only without 3 (exact McNemar p = 0.625); both right 47, both wrong 16.
- right only with: sub-verse636 (11T)
- right only without: sub-verse067 (normal), sub-verse529 (normal), sub-verse604_dir-iso (L6)

## rsna, gt vertebrae (87 scans)

| group | scans | with: scans all right | without: scans all right | with: key vertebrae right | without: key vertebrae right | with: vertebrae right | without: vertebrae right |
|---|---|---|---|---|---|---|---|
| normal | 87 | 87/87 (100 %) | 87/87 (100 %) | - | - | 829/829 (100 %) | 829/829 (100 %) |
| **all** | 87 | 87/87 (100 %) | 87/87 (100 %) | - | - | 829/829 (100 %) | 829/829 (100 %) |

Paired: right only with 0, right only without 0 (exact McNemar p = 1.000); both right 87, both wrong 0.

## rsna, pipeline vertebrae (87 scans)

| group | scans | with: scans all right | without: scans all right | with: key vertebrae right | without: key vertebrae right | with: vertebrae right | without: vertebrae right |
|---|---|---|---|---|---|---|---|
| normal | 87 | 51/87 (59 %) | 51/87 (59 %) | - | - | 781/829 (94 %) | 780/829 (94 %) |
| **all** | 87 | 51/87 (59 %) | 51/87 (59 %) | - | - | 781/829 (94 %) | 780/829 (94 %) |

Paired: right only with 0, right only without 0 (exact McNemar p = 1.000); both right 51, both wrong 36.


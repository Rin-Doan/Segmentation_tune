# Rib check: which vertebra touches a rib

Ground-truth vertebrae (gt caches of experiment3/level) and TotalSegmentator's ribs (landmarks.py). **touching** = training.py's rule, what the model reads: >= 3 rib voxels within 8 mm; **rib-bearing** = the touching rib (the main one per side) is >= 15 mm long (whole column in view). **owns** = each rib piece belongs to the one vertebra with the most of its voxels within 8 mm. Expected: T1-T12 / T13 rib-bearing, C1-C7 and L1-L6 not. Script: rib_check.py; every vertebra: per_vertebra.csv.

## Rib-bearing vertebrae per level (training.py rule)

| level | VerSe train+val | VerSe test | RSNA2022 |
|---|---|---|---|
| C1 | 0/64 (0 %) | 0/12 (0 %) | 0/87 (0 %) |
| C2 | 0/64 (0 %) | 0/12 (0 %) | 0/87 (0 %) |
| C3 | 0/67 (0 %) | 0/13 (0 %) | 0/87 (0 %) |
| C4 | 0/67 (0 %) | 0/14 (0 %) | 0/87 (0 %) |
| C5 | 0/73 (0 %) | 0/17 (0 %) | 0/87 (0 %) |
| C6 | 0/79 (0 %) | 0/19 (0 %) | 0/87 (0 %) |
| C7 | 19/107 (18 %) | 9/22 (41 %) | 19/87 (22 %) |
| T1 | 145/149 (97 %) | 31/31 (100 %) | 87/87 (100 %) |
| T2 | 158/162 (98 %) | 36/36 (100 %) | 79/79 (100 %) |
| T3 | 145/147 (99 %) | 35/35 (100 %) | 47/50 (94 %) |
| T4 | 134/140 (96 %) | 34/34 (100 %) | 3/4 (75 %) |
| T5 | 130/131 (99 %) | 34/34 (100 %) |  |
| T6 | 123/126 (98 %) | 34/34 (100 %) |  |
| T7 | 130/131 (99 %) | 35/35 (100 %) |  |
| T8 | 136/138 (99 %) | 38/38 (100 %) |  |
| T9 | 165/167 (99 %) | 48/48 (100 %) |  |
| T10 | 194/196 (99 %) | 53/53 (100 %) |  |
| T11 | 202/211 (96 %) | 55/57 (96 %) |  |
| T12 | 158/219 (72 %) | 44/53 (83 %) |  |
| T13 | 3/3 (100 %) | 2/3 (67 %) |  |
| L1 | 24/238 (10 %) | 5/60 (8 %) |  |
| L2 | 0/237 (0 %) | 0/60 (0 %) |  |
| L3 | 0/236 (0 %) | 0/59 (0 %) |  |
| L4 | 0/233 (0 %) | 0/59 (0 %) |  |
| L5 | 0/229 (0 %) | 0/47 (0 %) |  |
| L6 | 0/30 (0 %) | 0/20 (0 %) |  |

Per side (all groups), thoracic vertebrae whose rib on that side is not counted:

| level | left | right |
|---|---|---|
| T1 | 9/267 | 9/267 |
| T2 | 7/277 | 6/277 |
| T3 | 14/232 | 7/232 |
| T4 | 69/178 | 8/178 |
| T5 | 62/165 | 1/165 |
| T6 | 54/160 | 4/160 |
| T7 | 15/166 | 1/166 |
| T8 | 8/176 | 3/176 |
| T9 | 10/215 | 2/215 |
| T10 | 5/249 | 7/249 |
| T11 | 22/268 | 54/268 |
| T12 | 75/272 | 201/272 |
| T13 | 2/6 | 4/6 |

## Disagreements with the anatomy (training.py rule), by reason

| group | level | reason | vertebrae |
|---|---|---|---|
| VerSe train+val | C7 | owns the rib (more of it within 8 mm than any other vertebra) | 3 |
| VerSe train+val | C7 | touches the rib of T1 | 16 |
| VerSe train+val | T1 | no rib within 30 mm | 1 |
| VerSe train+val | T1 | touching rib < 15 mm | 3 |
| VerSe train+val | T2 | touching rib < 15 mm | 3 |
| VerSe train+val | T2 | touching rib < 15 mm (vertebra at the scan bottom) | 1 |
| VerSe train+val | T3 | touching rib < 15 mm | 2 |
| VerSe train+val | T4 | nearest rib 8-30 mm away | 4 |
| VerSe train+val | T4 | touching rib < 15 mm | 2 |
| VerSe train+val | T5 | touching rib < 15 mm | 1 |
| VerSe train+val | T6 | nearest rib 8-30 mm away (scan edge) | 1 |
| VerSe train+val | T6 | touching rib < 15 mm | 2 |
| VerSe train+val | T7 | no rib within 30 mm (vertebra at the scan top) | 1 |
| VerSe train+val | T8 | nearest rib 8-30 mm away | 1 |
| VerSe train+val | T8 | touching rib < 15 mm | 1 |
| VerSe train+val | T9 | touching rib < 15 mm | 2 |
| VerSe train+val | T10 | touching rib < 15 mm | 2 |
| VerSe train+val | T11 | nearest rib 8-30 mm away | 6 |
| VerSe train+val | T11 | nearest rib 8-30 mm away (scan edge) | 2 |
| VerSe train+val | T11 | touching rib < 15 mm | 1 |
| VerSe train+val | T12 | nearest rib 8-30 mm away | 58 |
| VerSe train+val | T12 | nearest rib 8-30 mm away (scan edge) | 1 |
| VerSe train+val | T12 | touching rib < 15 mm | 2 |
| VerSe train+val | L1 | owns the rib (more of it within 8 mm than any other vertebra) | 22 |
| VerSe train+val | L1 | touches the rib of T12 | 2 |
| VerSe test | C7 | owns the rib (more of it within 8 mm than any other vertebra) | 7 |
| VerSe test | C7 | touches the rib of T1 | 2 |
| VerSe test | T11 | nearest rib 8-30 mm away | 2 |
| VerSe test | T12 | nearest rib 8-30 mm away | 9 |
| VerSe test | T13 | nearest rib 8-30 mm away | 1 |
| VerSe test | L1 | owns the rib (more of it within 8 mm than any other vertebra) | 4 |
| VerSe test | L1 | touches the rib of T12 | 1 |
| RSNA2022 | C7 | touches the rib of T1 | 19 |
| RSNA2022 | T3 | touching rib < 15 mm | 1 |
| RSNA2022 | T3 | touching rib < 15 mm (vertebra at the scan bottom) | 2 |
| RSNA2022 | T4 | nearest rib 8-30 mm away (scan edge) | 1 |

## Test sets: every disagreeing vertebra and the level model (level_no_sacrum best, gated decoder, gt vertebrae)

| set | scan | level | level model | left: touching ribs (TS number:length/voxels) / nearest | right | reason |
|---|---|---|---|---|---|---|
| test | sub-verse067 | T12 | **wrong** | - / 17.8 mm | - / 12.0 mm | nearest rib 12 mm away (> 8) |
| test | sub-verse088 | L1 | **wrong** | 12L:26mm/18v / 6.2 mm | - / 9.2 mm | owns the rib (more of it within 8 mm than any other vertebra) |
| test | sub-verse108 | T12 | right | - / 7.7 mm | - / 10.6 mm | nearest rib 8 mm away (> 8) |
| test | sub-verse252 | T12 | **wrong** | - / 17.4 mm | - / 7.8 mm | nearest rib 8 mm away (> 8) |
| test | sub-verse410_split-verse267 | T12 | right | - / 15.9 mm | - / 12.0 mm | nearest rib 12 mm away (> 8) |
| test | sub-verse417_split-verse277 | L1 | right | 12L:47mm/11v / 7.0 mm | - / 11.2 mm | owns the rib (more of it within 8 mm than any other vertebra) |
| test | sub-verse417_split-verse278 | L1 | right | 12L:67mm/17v / 6.9 mm | - / 11.2 mm | owns the rib (more of it within 8 mm than any other vertebra) |
| test | sub-verse507_dir-ax | T12 | **wrong** | - / 10.9 mm | - / 9.1 mm | nearest rib 9 mm away (> 8) |
| test | sub-verse530 | T12 | right | - / 9.0 mm | - / 10.6 mm | nearest rib 9 mm away (> 8) |
| test | sub-verse531 | T12 | **wrong** | - / 17.7 mm | - / 18.1 mm | nearest rib 18 mm away (> 8) |
| test | sub-verse559 | T11 | right | - / 9.0 mm | - / 9.2 mm | nearest rib 9 mm away (> 8) |
| test | sub-verse573 | C7 | right | - / 8.7 mm | 1R:118mm/29v / 5.0 mm | touches the rib of T1 |
| test | sub-verse582_dir-iso | T11 | right | - / 8.1 mm | - / 9.0 mm | nearest rib 8 mm away (> 8) |
| test | sub-verse582_dir-iso | T13 | **wrong** | - / 22.5 mm | - / 24.2 mm | nearest rib 22 mm away (> 8) |
| test | sub-verse635 | T12 | right | - / 12.0 mm | - / 7.8 mm | nearest rib 8 mm away (> 8) |
| test | sub-verse636 | C7 | right | 1L:110mm/3v / 7.3 mm | 1R:111mm/32v / 5.6 mm | touches the rib of T1 |
| test | sub-verse642_dir-sag | C7 | **wrong** | - / 8.6 mm | 1R:82mm/140v 2R:14mm/41v / 2.1 mm | owns the rib (more of it within 8 mm than any other vertebra) |
| test | sub-verse643 | C7 | right | 1L:14mm/115v 2L:20mm/16v / 0.0 mm | 1R:113mm/372v / 0.0 mm | owns the rib (more of it within 8 mm than any other vertebra) |
| test | sub-verse644 | C7 | right | - / 10.5 mm | 1R:90mm/10v / 6.2 mm | owns the rib (more of it within 8 mm than any other vertebra) |
| test | sub-verse644 | T12 | right | - / 8.2 mm | - / 10.9 mm | nearest rib 8 mm away (> 8) |
| test | sub-verse646_dir-iso | C7 | right | 1L:40mm/146v / 0.0 mm | 1R:21mm/135v / 0.0 mm | owns the rib (more of it within 8 mm than any other vertebra) |
| test | sub-verse647_dir-sag | C7 | right | 1L:59mm/19v / 5.6 mm | 1R:41mm/23v / 6.4 mm | owns the rib (more of it within 8 mm than any other vertebra) |
| test | sub-verse649_dir-sag | C7 | right | - / 10.1 mm | 1R:61mm/21v / 5.2 mm | owns the rib (more of it within 8 mm than any other vertebra) |
| test | sub-verse650_dir-iso | C7 | right | 1L:30mm/23v / 4.5 mm | 1R:57mm/155v 2R:103mm/35v / 0.0 mm | owns the rib (more of it within 8 mm than any other vertebra) |
| test | sub-verse803_dir-iso | L1 | right | - / 8.1 mm | 12R:34mm/22v / 5.6 mm | touches the rib of T12 |
| test | sub-verse821 | L1 | right | - / 19.1 mm | 12R:25mm/141v / 0.0 mm | owns the rib (more of it within 8 mm than any other vertebra) |
| rsna | 1.2.826.0.1.3680043.1573 | C7 | right | - / 9.8 mm | 1R:46mm/29v / 5.6 mm | touches the rib of T1 |
| rsna | 1.2.826.0.1.3680043.17960 | C7 | right | - / 10.6 mm | 1R:110mm/17v / 6.5 mm | touches the rib of T1 |
| rsna | 1.2.826.0.1.3680043.19333 | C7 | right | - / 12.2 mm | 1R:48mm/4v / 7.6 mm | touches the rib of T1 |
| rsna | 1.2.826.0.1.3680043.24606 | C7 | right | - / 7.7 mm | 1R:111mm/11v / 7.5 mm | touches the rib of T1 |
| rsna | 1.2.826.0.1.3680043.26068 | C7 | right | - / 9.7 mm | 1R:108mm/22v / 5.6 mm | touches the rib of T1 |
| rsna | 1.2.826.0.1.3680043.26110 | C7 | right | - / 8.7 mm | 1R:98mm/12v / 6.5 mm | touches the rib of T1 |
| rsna | 1.2.826.0.1.3680043.27292 | C7 | right | - / 9.6 mm | 1R:63mm/5v / 6.9 mm | touches the rib of T1 |
| rsna | 1.2.826.0.1.3680043.27752 | C7 | right | - / 10.5 mm | 1R:67mm/4v / 6.9 mm | touches the rib of T1 |
| rsna | 1.2.826.0.1.3680043.3168 | C7 | right | - / 13.0 mm | 1R:27mm/9v / 6.2 mm | touches the rib of T1 |
| rsna | 1.2.826.0.1.3680043.32071 | T3 | right | 3L:11mm/83v / 3.3 mm | 3R:15mm/134v / 2.1 mm | touching rib < 15 mm (vertebra at the scan bottom) |
| rsna | 1.2.826.0.1.3680043.32280 | C7 | right | - / 8.8 mm | 1R:52mm/8v / 7.1 mm | touches the rib of T1 |
| rsna | 1.2.826.0.1.3680043.32370 | C7 | right | - / 13.1 mm | 1R:75mm/11v / 6.2 mm | touches the rib of T1 |
| rsna | 1.2.826.0.1.3680043.32436 | C7 | right | - / 7.5 mm | 1R:79mm/13v / 6.2 mm | touches the rib of T1 |
| rsna | 1.2.826.0.1.3680043.32436 | T3 | right | - / 7.8 mm | 3R:9mm/18v / 6.4 mm | touching rib < 15 mm |
| rsna | 1.2.826.0.1.3680043.32436 | T4 | right | - / 27.6 mm | - / 26.0 mm | nearest rib 26 mm away (> 8) (vertebra at the scan bottom) |
| rsna | 1.2.826.0.1.3680043.32590 | C7 | right | - / 11.4 mm | 1R:56mm/65v / 5.0 mm | touches the rib of T1 |
| rsna | 1.2.826.0.1.3680043.32658 | C7 | right | - / 11.4 mm | 1R:76mm/50v / 4.2 mm | touches the rib of T1 |
| rsna | 1.2.826.0.1.3680043.3992 | C7 | right | 1L:93mm/25v / 5.6 mm | 1R:83mm/50v / 5.0 mm | touches the rib of T1 |
| rsna | 1.2.826.0.1.3680043.4202 | C7 | right | - / 10.5 mm | 1R:94mm/20v / 6.2 mm | touches the rib of T1 |
| rsna | 1.2.826.0.1.3680043.6078 | C7 | right | - / 8.6 mm | 1R:50mm/38v / 4.7 mm | touches the rib of T1 |
| rsna | 1.2.826.0.1.3680043.6078 | T3 | right | - / 18.1 mm | 3R:8mm/20v / 5.6 mm | touching rib < 15 mm (vertebra at the scan bottom) |
| rsna | 1.2.826.0.1.3680043.8330 | C7 | right | - / 12.2 mm | 1R:46mm/4v / 7.5 mm | touches the rib of T1 |
| rsna | 1.2.826.0.1.3680043.8884 | C7 | right | - / 10.4 mm | 1R:110mm/4v / 7.5 mm | touches the rib of T1 |

## TotalSegmentator's rib number vs the level of the vertebra owning the rib (never a model input)

| group | number = level | one higher | one lower |
|---|---|---|---|
| VerSe train+val | 3210 (96 %) | 59 | 79 |
| VerSe test | 753 (84 %) | 97 | 47 |
| RSNA2022 | 427 (100 %) | 0 | 0 |


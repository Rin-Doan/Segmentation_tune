# Level-aware Dice: pipeline level maps (level_no_sacrum, best) vs zero-shot TotalSegmentator

Dice of ground-truth vertebra L = Dice(gt == L, prediction == L), whole scan at 0.7 mm. A vertebra with the wrong level scores ~0. Pipeline = stage 2 level maps (stage 1 vertebrae where the components mask has a part, TS C1 / C2; C1 / C2 / S1 / sacrum masked from the 4-colour input). TotalSegmentator = stage 1's TS decoder (released weights). Mean over vertebrae; per-scan = mean of each scan's vertebra mean. Script: analysis/level_dice.py; every vertebra: per_vertebra.csv.

| set | vertebrae | pipeline: mean Dice | TS: mean Dice | pipeline: median | TS: median | pipeline: per-scan mean | TS: per-scan mean | pipeline: Dice >= 0.5 | TS: Dice >= 0.5 |
|---|---|---|---|---|---|---|---|---|---|
| VerSe test | 905 | 0.823 | 0.678 | 0.932 | 0.915 | 0.821 | 0.646 | 802/905 | 659/905 |
| RSNA2022 | 829 | 0.852 | 0.922 | 0.912 | 0.925 | 0.852 | 0.922 | 780/829 | 829/829 |

## By region and by whether the pipeline named the vertebra right

| set | group | vertebrae | pipeline: mean Dice | TS: mean Dice |
|---|---|---|---|---|
| VerSe test | cervical | 109 | 0.852 | 0.891 |
| VerSe test | thoracic | 491 | 0.839 | 0.720 |
| VerSe test | lumbar | 305 | 0.787 | 0.536 |
| VerSe test | level right (stage 2) | 802 | 0.927 | 0.715 |
| VerSe test | level wrong or missed (stage 2) | 103 | 0.016 | 0.394 |
| RSNA2022 | cervical | 609 | 0.881 | 0.917 |
| RSNA2022 | thoracic | 220 | 0.771 | 0.935 |
| RSNA2022 | level right (stage 2) | 781 | 0.896 | 0.922 |
| RSNA2022 | level wrong or missed (stage 2) | 48 | 0.123 | 0.921 |

## By level

| set | level | n | pipeline | TS |
|---|---|---|---|---|
| VerSe test | C1 | 12 | 0.896 | 0.896 |
| VerSe test | C2 | 12 | 0.919 | 0.919 |
| VerSe test | C3 | 13 | 0.869 | 0.898 |
| VerSe test | C4 | 14 | 0.852 | 0.897 |
| VerSe test | C5 | 17 | 0.800 | 0.866 |
| VerSe test | C6 | 19 | 0.825 | 0.884 |
| VerSe test | C7 | 22 | 0.847 | 0.888 |
| VerSe test | T1 | 31 | 0.886 | 0.859 |
| VerSe test | T2 | 36 | 0.892 | 0.819 |
| VerSe test | T3 | 35 | 0.868 | 0.760 |
| VerSe test | T4 | 34 | 0.865 | 0.735 |
| VerSe test | T5 | 34 | 0.841 | 0.717 |
| VerSe test | T6 | 34 | 0.845 | 0.653 |
| VerSe test | T7 | 35 | 0.851 | 0.625 |
| VerSe test | T8 | 38 | 0.860 | 0.650 |
| VerSe test | T9 | 48 | 0.839 | 0.694 |
| VerSe test | T10 | 53 | 0.815 | 0.686 |
| VerSe test | T11 | 57 | 0.825 | 0.736 |
| VerSe test | T12 | 53 | 0.764 | 0.775 |
| VerSe test | T13 | 3 | 0.633 | 0.000 |
| VerSe test | L1 | 60 | 0.834 | 0.800 |
| VerSe test | L2 | 60 | 0.831 | 0.707 |
| VerSe test | L3 | 59 | 0.800 | 0.522 |
| VerSe test | L4 | 59 | 0.744 | 0.386 |
| VerSe test | L5 | 47 | 0.683 | 0.412 |
| VerSe test | L6 | 20 | 0.839 | 0.000 |
| RSNA2022 | C1 | 87 | 0.920 | 0.920 |
| RSNA2022 | C2 | 87 | 0.933 | 0.933 |
| RSNA2022 | C3 | 87 | 0.863 | 0.913 |
| RSNA2022 | C4 | 87 | 0.853 | 0.910 |
| RSNA2022 | C5 | 87 | 0.860 | 0.909 |
| RSNA2022 | C6 | 87 | 0.861 | 0.910 |
| RSNA2022 | C7 | 87 | 0.877 | 0.926 |
| RSNA2022 | T1 | 87 | 0.835 | 0.939 |
| RSNA2022 | T2 | 79 | 0.763 | 0.935 |
| RSNA2022 | T3 | 50 | 0.670 | 0.930 |
| RSNA2022 | T4 | 4 | 0.780 | 0.915 |

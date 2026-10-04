# Saved previews ranked by false-positive count

FP means an unmatched predicted instance under class-agnostic IoU > 0.5 matching.
This does not establish annotation omissions; segmentation errors can also produce FP.

| Rank | Tissue | Patch | GT | Predicted | TP | FP | FN | FP / predicted |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Stomach | 2418 | 14 | 16 | 6 | 10 | 8 | 62.5% |
| 2 | Kidney | 888 | 59 | 46 | 37 | 9 | 22 | 19.6% |
| 3 | Ovarian | 898 | 15 | 17 | 9 | 8 | 6 | 47.1% |
| 4 | HeadNeck | 2012 | 21 | 25 | 18 | 7 | 3 | 28.0% |
| 5 | Kidney | 2153 | 19 | 22 | 15 | 7 | 4 | 31.8% |
| 6 | Ovarian | 2298 | 16 | 20 | 13 | 7 | 3 | 35.0% |
| 7 | Skin | 2380 | 34 | 29 | 22 | 7 | 12 | 24.1% |
| 8 | Uterus | 970 | 24 | 22 | 16 | 6 | 8 | 27.3% |
| 9 | Cervix | 1675 | 16 | 19 | 13 | 6 | 3 | 31.6% |
| 10 | HeadNeck | 2005 | 15 | 19 | 13 | 6 | 2 | 31.6% |

## 1. Stomach — patch 2418 — FP 10

![Stomach patch 2418](<Stomach/Stomach_p2418.png>)

## 2. Kidney — patch 888 — FP 9

![Kidney patch 888](<Kidney/Kidney_p0888.png>)

## 3. Ovarian — patch 898 — FP 8

![Ovarian patch 898](<Ovarian/Ovarian_p0898.png>)

## 4. HeadNeck — patch 2012 — FP 7

![HeadNeck patch 2012](<HeadNeck/HeadNeck_p2012.png>)

## 5. Kidney — patch 2153 — FP 7

![Kidney patch 2153](<Kidney/Kidney_p2153.png>)

## 6. Ovarian — patch 2298 — FP 7

![Ovarian patch 2298](<Ovarian/Ovarian_p2298.png>)

## 7. Skin — patch 2380 — FP 7

![Skin patch 2380](<Skin/Skin_p2380.png>)

## 8. Uterus — patch 970 — FP 6

![Uterus patch 970](<Uterus/Uterus_p0970.png>)

## 9. Cervix — patch 1675 — FP 6

![Cervix patch 1675](<Cervix/Cervix_p1675.png>)

## 10. HeadNeck — patch 2005 — FP 6

![HeadNeck patch 2005](<HeadNeck/HeadNeck_p2005.png>)

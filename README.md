# OpenCV image processing lab

Run `python3 lab.py` to process the PNGs from `Images(1).zip` in `images/` and regenerate `results/`. The script uses OpenCV and NumPy. If needed, install them with `python3 -m pip install opencv-python numpy`.

## Task 1 — Simple thresholding and Otsu

The script binarized `scanned_doc1.png` at four fixed thresholds and used Otsu to choose a threshold automatically. With `THRESH_BINARY`, grayscale pixels at or below the threshold become black. Otsu selected **144** by maximizing the separation between the two grayscale classes.

| Method | Result on this scan | Mean OCR confidence |
| --- | --- | ---: |
| Fixed `T=80` | Thin strokes broke up and several words were misread. | 71 |
| Fixed `T=140` | Strokes stayed intact, the paper was clean, and OCR read all five lines correctly. | 94 |
| Fixed `T=170` | Strokes were thicker and small speckles appeared. OCR still read all five lines correctly. | 94 |
| Fixed `T=195` | Paper texture became black speckles, obscuring the text. | 22 |
| Otsu `T=144` | Strokes stayed intact, the paper was clean, and OCR read all five lines correctly. | 93 |

**Fixed `T=140` had a slight edge in this comparison.** Its strokes were a little thinner than Otsu’s and the OCR confidence was one point higher. Both yielded the same correct transcription, so the observed OCR quality was effectively tied. Otsu reached that result automatically. [Thresholding comparison](results/task1_comparison.png)

OCR checks used Tesseract with the English `tessdata_best` model, single-block page segmentation (`--psm 6`), and 2× nearest-neighbor enlargement. Confidence is the engine’s reported mean on a 0–100 scale.

## Task 2 — Adaptive parameter tuning

The script applied `ADAPTIVE_THRESH_GAUSSIAN_C` to `scanned_doc2.png` with `blockSize` values `11`, `21`, `35`, and `51`, and `C` values `2`, `5`, `8`, `12`, and `16`. The comparison shows the lower-right crop at `x=225–394`, `y=195–409`, where gray mottling is visible beside the final lines. Each panel also counts the black pixels in a blank `62×49` patch to the right of the last two lines. [Original shadow crop](results/task2_shadow_original.png) · [All 20 combinations](results/task2_shadow_comparison.png)

**`blockSize=51` and `C=16` gave the best balance among the tested settings.** The 51-pixel neighborhood averaged over the local mottling while keeping character strokes intact. Increasing `C` from 2 to 16 lowered the local threshold, which reduced the black pixels in the blank patch from 878 to 39, about 1.3% of the patch. `blockSize=11, C=16` left only 32 stray pixels in the patch but showed thinner, less complete strokes. The `51, 16` output had the highest full-page OCR confidence of the 20 runs, 92. [Best adaptive output](results/task2_adaptive_best.png)

## Task 3 — Canny edge sensitivity

Both passes used the same 3×3 Gaussian blur and L2 gradient magnitude. The high threshold sets the minimum strength for a strong edge. The low threshold lets weaker edges survive when connected to strong ones.

| Pass | `low_threshold` | `high_threshold` | Result |
| --- | ---: | ---: | --- |
| Outer boundary | 80 | 180 | Kept the strongest transitions. A band around the GrabCut car mask isolated edges near the silhouette from strong lines in the car interior and surrounding scene. |
| Fine details | 20 | 55 | Retained weaker connected edges around the grille, headlights, and visible front wheel. The expanded car mask limited the result to the foreground. |

Before masking, the two passes produced 8,091 and 14,023 edge pixels, respectively. In the small crop around the visible front wheel, the lower settings increased the raw count from 401 to 467. The wheel is nearly edge-on and partly in shadow, so the detail pass reveals rim features with limited spoke visibility. The dark lower silhouette also has gaps. GrabCut used a coarse polygon specific to this photograph, and the comparison includes both raw Canny outputs. [Canny comparison](results/task3_canny_comparison.png)

## Task 4 — Aspect-ratio contour filtering

The script inverted an Otsu binary mask of `jerry.png` at `T=180` so darker regions became foreground. `cv.findContours` with `RETR_LIST` found 12 contours, including nested contours. For each contour, `cv.boundingRect` supplied the width and height. The script drew and labeled the four contours with `0.8 ≤ width / height ≤ 1.2`. [Labeled contours](results/task4_filtered_contours.png)

| Bounding-box origin `(x, y)` | Width × height | Aspect ratio |
| --- | ---: | ---: |
| `(331, 27)` | 37 × 35 | 1.057 |
| `(330, 62)` | 39 × 36 | 1.083 |
| `(158, 207)` | 3 × 3 | 1.000 |
| `(352, 315)` | 26 × 27 | 0.963 |

The rule checks whether the bounding box is roughly square. A small speck or a triangular region can pass the same rule as a circular or square object.

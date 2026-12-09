from pathlib import Path

import cv2 as cv
import numpy as np


ROOT = Path(__file__).resolve().parent
IMAGES = ROOT / "images"
RESULTS = ROOT / "results"
FIXED_THRESHOLDS = (80, 140, 170, 195)
BLOCK_SIZES = (11, 21, 35, 51)
C_VALUES = (2, 5, 8, 12, 16)
BEST_ADAPTIVE = (51, 16)
OUTER_THRESHOLDS = (80, 180)
DETAIL_THRESHOLDS = (20, 55)


def read_image(filename, mode=cv.IMREAD_GRAYSCALE):
    path = IMAGES / filename
    image = cv.imread(str(path), mode)
    if image is None:
        raise FileNotFoundError(f"Could not read {path}")
    return image


def save_image(filename, image):
    path = RESULTS / filename
    if not cv.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")


def comparison_grid(cells, columns):
    tiles = []
    for title, image in cells:
        if image.ndim == 2:
            image = cv.cvtColor(image, cv.COLOR_GRAY2BGR)
        tile = cv.copyMakeBorder(
            image, 26, 6, 6, 6, cv.BORDER_CONSTANT, value=(232, 232, 232)
        )
        cv.putText(tile, title, (6, 18), cv.FONT_HERSHEY_SIMPLEX,
                   0.45, (30, 30, 30), 1, cv.LINE_AA)
        tiles.append(tile)
    rows = [np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)]
    return np.vstack(rows)


def compare_thresholding():
    gray = read_image("scanned_doc1.png")
    cells = [("Original", gray)]
    for threshold in FIXED_THRESHOLDS:
        _, binary = cv.threshold(gray, threshold, 255, cv.THRESH_BINARY)
        save_image(f"task1_fixed_{threshold}.png", binary)
        cells.append((f"Fixed threshold {threshold}", binary))

    threshold, otsu = cv.threshold(gray, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    save_image("task1_otsu.png", otsu)
    cells.append((f"Otsu threshold {threshold:g}", otsu))
    save_image("task1_comparison.png", comparison_grid(cells, columns=3))
    print(f"Task 1: Otsu selected T={threshold:g}")


def tune_adaptive_thresholding():
    gray = read_image("scanned_doc2.png")
    shadow = np.s_[195:410, 225:395]
    blank_paper = np.s_[358:407, 332:394]
    save_image("task2_shadow_original.png", gray[shadow])

    cells = []
    for block_size in BLOCK_SIZES:
        for offset in C_VALUES:
            binary = cv.adaptiveThreshold(
                gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY,
                block_size, offset,
            )
            blank_pixels = binary[blank_paper]
            speckles = np.count_nonzero(blank_pixels == 0)
            cells.append((f"B={block_size} C={offset} | {speckles} black", binary[shadow]))
            if (block_size, offset) == BEST_ADAPTIVE:
                save_image("task2_adaptive_best.png", binary)
                print(f"Task 2: blockSize={block_size}, C={offset}; "
                      f"{speckles}/{blank_pixels.size} black pixels in the blank patch")
    save_image("task2_shadow_comparison.png", comparison_grid(cells, columns=len(C_VALUES)))


def segment_car(image):
    # This coarse polygon locates the taxi in the supplied frame. GrabCut refines its boundary.
    polygon = np.array([
        (23, 211), (27, 142), (34, 113), (35, 102), (46, 91),
        (59, 59), (76, 48), (106, 41), (149, 40), (151, 30),
        (179, 30), (185, 42), (219, 43), (247, 50), (257, 64),
        (267, 89), (281, 89), (293, 95), (290, 108), (278, 111),
        (281, 122), (294, 148), (299, 204), (292, 239), (287, 248),
        (258, 249), (232, 246), (76, 249), (60, 248), (48, 239),
        (34, 236), (24, 224),
    ], dtype=np.int32)
    rough_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv.fillPoly(rough_mask, [polygon], 255)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (13, 13))

    seeds = np.full(rough_mask.shape, cv.GC_BGD, dtype=np.uint8)
    seeds[cv.dilate(rough_mask, kernel) != 0] = cv.GC_PR_BGD
    seeds[rough_mask != 0] = cv.GC_PR_FGD
    seeds[cv.erode(rough_mask, kernel) != 0] = cv.GC_FGD
    cv.setRNGSeed(0)
    cv.grabCut(image, seeds, None, None, None, 4, cv.GC_INIT_WITH_MASK)
    foreground = (seeds == cv.GC_FGD) | (seeds == cv.GC_PR_FGD)
    return foreground.astype(np.uint8) * 255


def compare_canny():
    car = read_image("car.png", cv.IMREAD_COLOR)
    gray = cv.cvtColor(car, cv.COLOR_BGR2GRAY)
    smoothed = cv.GaussianBlur(gray, (3, 3), 0)
    outer_raw = cv.Canny(smoothed, *OUTER_THRESHOLDS, L2gradient=True)
    detail_raw = cv.Canny(smoothed, *DETAIL_THRESHOLDS, L2gradient=True)

    car_mask = segment_car(car)
    outline_kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (13, 13))
    detail_kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    outline_band = cv.morphologyEx(car_mask, cv.MORPH_GRADIENT, outline_kernel)
    outer = cv.bitwise_and(outer_raw, outline_band)
    detail = cv.bitwise_and(detail_raw, cv.dilate(car_mask, detail_kernel))

    save_image("task3_outer_edges.png", outer)
    save_image("task3_detail_edges.png", detail)
    cells = [
        ("Original", car),
        ("Raw Canny {} / {}".format(*OUTER_THRESHOLDS), outer_raw),
        ("Car silhouette edges", outer),
        ("GrabCut car mask", car_mask),
        ("Raw Canny {} / {}".format(*DETAIL_THRESHOLDS), detail_raw),
        ("Car detail edges", detail),
    ]
    save_image("task3_canny_comparison.png", comparison_grid(cells, columns=3))
    print(f"Task 3: raw Canny detected {cv.countNonZero(outer_raw):,} outer-setting "
          f"edge pixels and {cv.countNonZero(detail_raw):,} detail-setting edge pixels")


def filter_contours():
    gray = read_image("jerry.png")
    threshold, binary = cv.threshold(gray, 0, 255, cv.THRESH_BINARY_INV | cv.THRESH_OTSU)
    contours, _ = cv.findContours(binary, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    marked = cv.cvtColor(gray, cv.COLOR_GRAY2BGR)
    accepted = 0
    for contour in contours:
        x, y, width, height = cv.boundingRect(contour)
        aspect_ratio = width / height
        if 0.8 <= aspect_ratio <= 1.2:
            accepted += 1
            cv.drawContours(marked, [contour], -1, (60, 205, 25), 2)
            label = f"w/h={aspect_ratio:.2f}"
            font = cv.FONT_HERSHEY_SIMPLEX
            (label_width, _), _ = cv.getTextSize(label, font, 0.43, 1)
            label_x = min(x + width + 7, marked.shape[1] - label_width - 3)
            label_y = min(max(y + 14, 16), marked.shape[0] - 4)
            origin = (label_x, label_y)
            cv.putText(marked, label, origin, font, 0.43, (255, 255, 255), 3, cv.LINE_AA)
            cv.putText(marked, label, origin, font, 0.43, (25, 105, 5), 1, cv.LINE_AA)
            print(f"  ({x}, {y}) {width} x {height}, w/h={aspect_ratio:.3f}")

    save_image("task4_contours_mask.png", binary)
    save_image("task4_filtered_contours.png", marked)
    print(f"Task 4: kept {accepted} of {len(contours)} contours using Otsu T={threshold:g}")


def main():
    RESULTS.mkdir(exist_ok=True)
    compare_thresholding()
    tune_adaptive_thresholding()
    compare_canny()
    filter_contours()


if __name__ == "__main__":
    main()

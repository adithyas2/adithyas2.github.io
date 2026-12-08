import numpy as np
import cv2
from skimage.filters import gaussian, sobel_v, sobel_h
from scipy.ndimage import uniform_filter


POT_WIDTH_IN = 3.5   # the pot is exactly 3.5 inches across the top


def median_frame(frame_paths, max_frames=40):
    """
    Median of a bunch of photos from the same batch. The camera does not move
    inside a batch so the pot stays in the same place, and the median gets rid
    of things that change from frame to frame (leaves moving, light flicker).
    """
    step = max(1, len(frame_paths) // max_frames)
    stack = []
    for p in frame_paths[::step][:max_frames]:
        img = cv2.imread(p)[:, :, ::-1].astype(np.float64) / 255.0
        stack.append(img)
    return np.median(np.array(stack), axis=0)


def find_pot(med_img, plant_mask):
    """
    Find the black pot in the median photo of a batch and measure how wide it
    is in pixels.

    Thresholding did not work for the pot: the pot is about the same gray as
    the wall in the shade next to it. What does work is edges. The front of
    the pot below the rim is a smooth, almost flat patch, and its two sides
    are strong vertical edges (lecture 5, Sobel). So:
      1. find the stem = where the plant mask ends at the bottom
      2. take a band of rows just under that (the pot body), Sobel in x
      3. in every row walk left and right from the stem until the edge
         strength jumps, that is the side of the pot
      4. fit a straight line to the left side points and one to the right side
         points (the pot tapers a little), like a Hough line but simpler
      5. the rim is the strongest horizontal edge (Sobel in y) just above the
         band, evaluate both side lines there to get the rim width

    Returns a dict with rim_y, left_x, right_x, width_px, px_per_in
    or None if nothing was found.
    """
    H, W = med_img.shape[:2]
    gray = gaussian(med_img.mean(axis=2), sigma=1)
    gx = np.abs(sobel_v(gray))
    gy = np.abs(sobel_h(gray))

    rows = np.nonzero(plant_mask.any(axis=1))[0]
    if len(rows) == 0:
        return None
    bottom = rows.max()
    # middle of the plant left-right, the pot is under it. (the lowest plant
    # pixel is not always the stem, a leaf can hang down over the pot)
    stem_x = int(np.median(np.nonzero(plant_mask)[1]))

    # band of pot-body rows, stay above the time stamp at the bottom
    y0 = min(bottom + 10, H - 80)
    y1 = H - 35

    # vertical edges of the pot run over many rows, so average the x edge
    # strength over 7 rows, that makes the weak right side stand out more
    gx = uniform_filter(gx, size=(7, 1))

    lefts = []
    rights = []
    ys = []
    for y in range(y0, y1):
        row = gx[y]
        # how strong an edge has to be: well above the flat pot front
        flat = row[max(0, stem_x - 20):stem_x + 20]
        if flat.max() > 0.015:
            continue   # not a flat pot row (soil, rim lip)
        if plant_mask[y, max(0, stem_x - 20):stem_x + 20].any():
            continue   # a leaf hangs over the pot here, leaves are flat too
        T = 0.02
        xl = stem_x
        while xl > 0 and row[xl] < T:
            xl -= 1
        xr = stem_x
        while xr < W - 1 and row[xr] < T:
            xr += 1
        lefts.append(xl)
        rights.append(xr)
        ys.append(y)
    lefts = np.array(lefts, dtype=float)
    rights = np.array(rights, dtype=float)
    ys = np.array(ys, dtype=float)

    # throw away rows where one side ran off somewhere strange (median +- 10)
    good = (np.abs(lefts - np.median(lefts)) < 10) & \
           (np.abs(rights - np.median(rights)) < 10)
    if good.sum() < 5:
        return None
    left_fit = np.polyfit(ys[good], lefts[good], 1)
    right_fit = np.polyfit(ys[good], rights[good], 1)

    # rim = top edge of the pot's front face. The first flat pot row is just
    # under it, so look for the strongest horizontal edge (Sobel in y) in the
    # 30 rows above that row, between the two sides
    xa = int(np.median(lefts[good])) + 5
    xb = int(np.median(rights[good])) - 5
    first_row = int(ys[good][0])
    search = np.arange(max(0, first_row - 30), first_row + 1)
    strength = gy[search][:, xa:xb].mean(axis=1)
    rim_y = int(search[np.argmax(strength)])

    left_x = float(np.polyval(left_fit, rim_y))
    right_x = float(np.polyval(right_fit, rim_y))
    width_px = right_x - left_x

    return {
        "rim_y": rim_y,
        "left_x": int(round(left_x)),
        "right_x": int(round(right_x)),
        "width_px": width_px,
        "px_per_in": width_px / POT_WIDTH_IN,
        "band": (y0, y1),
        "stem_x": stem_x,
    }


def draw_ruler(img, pot, out_path, plant_top_y=None):
    """
    Draw a pixel ruler on the photo: a horizontal bar across the rim (the
    3.5 inch reference) and a vertical inch scale next to the plant, so the
    calibration can be checked by eye.
    """
    out = (img * 255).astype(np.uint8)[:, :, ::-1].copy()
    ppi = pot["px_per_in"]
    y = pot["rim_y"]
    xl = pot["left_x"]
    xr = pot["right_x"]

    # rim reference bar
    cv2.line(out, (xl, y), (xr, y), (0, 0, 255), 2)
    cv2.line(out, (xl, y - 8), (xl, y + 8), (0, 0, 255), 2)
    cv2.line(out, (xr, y - 8), (xr, y + 8), (0, 0, 255), 2)
    cv2.putText(out, f'3.5 in = {pot["width_px"]:.0f} px', (xl, y + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    # vertical ruler going up from the rim, tick every 1/2 inch
    rx = min(xr + 40, out.shape[1] - 30)
    top = 0
    cv2.line(out, (rx, y), (rx, top), (0, 255, 255), 2)
    k = 0
    while True:
        ty = int(round(y - k * ppi / 2))
        if ty < 0:
            break
        if k % 2 == 0:
            cv2.line(out, (rx - 10, ty), (rx + 10, ty), (0, 255, 255), 2)
            cv2.putText(out, f"{k // 2}\"", (rx + 14, ty + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        else:
            cv2.line(out, (rx - 5, ty), (rx + 5, ty), (0, 255, 255), 1)
        k += 1

    if plant_top_y is not None:
        cv2.line(out, (xl, plant_top_y), (rx, plant_top_y), (0, 255, 0), 1)
        h_in = (y - plant_top_y) / ppi
        cv2.putText(out, f"plant top: {h_in:.2f} in above rim",
                    (10, max(15, plant_top_y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    cv2.imwrite(out_path, out)

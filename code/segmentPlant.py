import numpy as np
from skimage import measure
from skimage.filters import gaussian
from skimage.morphology import opening, dilation, disk


def is_night_photo(img, min_color=0.02):
    """
    At night the camera switches to infrared and the picture is grayscale,
    so R, G and B are almost equal everywhere. There is no green to segment
    in those photos, so we detect them and leave them out.
    """
    color_spread = img.max(axis=2) - img.min(axis=2)
    return color_spread.mean() < min_color


def excess_green(img):
    """
    Excess green feature, ExG = 2g - r - b, computed on the normalized
    colors r = R/(R+G+B) etc. Dividing by the sum takes out the overall
    brightness, so a brighter or darker frame gives about the same value.

    img : ndarray (H, W, 3), RGB, float in [0, 1]
    """
    R = img[:, :, 0]
    G = img[:, :, 1]
    B = img[:, :, 2]
    total = R + G + B + 1e-6   # avoid divide by zero on black pixels

    r = R / total
    g = G / total
    b = B / total

    return 2 * g - r - b


def otsu_threshold(feature_img, num_bins=256):
    """
    Otsu's method written out by hand. Try every threshold on the histogram
    and keep the one with the largest between-class variance.
    """
    hist, bin_edges = np.histogram(feature_img.ravel(), bins=num_bins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    p = hist / hist.sum()

    best_t = bin_centers[0]
    best_var = 0
    for t in range(1, num_bins):
        w0 = p[:t].sum()   # background weight
        w1 = p[t:].sum()   # foreground weight
        if w0 == 0 or w1 == 0:
            continue

        mu0 = (p[:t] * bin_centers[:t]).sum() / w0
        mu1 = (p[t:] * bin_centers[t:]).sum() / w1

        between_var = w0 * w1 * (mu0 - mu1) ** 2
        if between_var > best_var:
            best_var = between_var
            best_t = bin_centers[t]

    return best_t


def remove_small_blobs(mask, min_size):
    # connected components, then drop the ones that are too small to be plant
    labels = measure.label(mask)
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_size
    keep[0] = False   # label 0 is the background
    return keep[labels]


def segment_plant(img, sigma=2, min_exg=0.05, min_size=100):
    """
    Segment the plant in one frame.

    Steps: Gaussian smoothing -> excess green -> Otsu threshold picked for
    this frame -> morphological opening -> remove small blobs.

    Parameters
    ----------
    img : ndarray (H, W, 3)
        RGB image, float in [0, 1].
    min_exg : float
        Lowest excess green value that we still call "green". Otsu always
        splits the histogram in two, even when there is no plant in the frame
        yet, so without this floor an empty frame gives a mask full of noise.

    Returns
    -------
    mask : ndarray (H, W) of bool
    thresh : float, the threshold used for this frame
    """
    blur_img = gaussian(img, sigma=sigma, channel_axis=2)

    exg = excess_green(blur_img)

    thresh = otsu_threshold(exg)
    thresh = max(thresh, min_exg)
    mask = exg > thresh

    # cleanup
    mask = opening(mask, disk(2))
    mask = remove_small_blobs(mask, min_size)

    return mask, thresh


def plant_envelope(day_masks, min_fraction=0.2, grow=15):
    """
    Where the plant can be in this batch, from the daytime masks.

    A pixel is in the envelope if it was plant in at least min_fraction of the
    day photos, then the envelope is dilated by `grow` pixels so the plant can
    still move/grow a little at night. The camera does not move inside a batch,
    so the night masks have to stay inside this.
    """
    stack = np.array(day_masks, dtype=np.float32)
    often = stack.mean(axis=0) >= min_fraction
    return dilation(often, disk(grow))


def segment_plant_night(img, envelope, sigma=2, min_size=300):
    """
    Segment the plant in an infrared (night) photo.

    In infrared the leaves reflect a lot and show up as the brightest thing in
    the picture. Over the whole photo Otsu does not work well, the white wall
    and window frame are about as bright as the leaves. But inside the plant
    envelope (from the day masks) there is only plant plus the bits of wall and
    dark shadow between the leaves, so one Otsu split is enough there:
      1. gray = mean of the channels (they are equal anyway at night), Gaussian
      2. Otsu (the same hand written one) on the gray values in the envelope
      3. keep pixels brighter than that and inside the envelope
      4. opening, remove small blobs, like in the day version

    Returns
    -------
    mask : ndarray (H, W) of bool
    thresh : float, the threshold used for this photo
    """
    gray = gaussian(img.mean(axis=2), sigma=sigma)

    vals = gray[envelope]
    if len(vals) == 0:
        return np.zeros(gray.shape, dtype=bool), 0
    t = otsu_threshold(vals)

    mask = (gray > t) & envelope

    # opening with a bigger disk than the day version, this also takes off the
    # thin white plant tag stuck in the soil, which is bright in infrared too
    mask = opening(mask, disk(4))
    mask = remove_small_blobs(mask, min_size)

    return mask, t


def is_colored_light(img):
    """
    Some photos were taken with the purple grow light or the blue lamp on.
    The whole picture gets a strong color cast and the excess green feature
    stops meaning anything (the plant turns dark purple). Normal photos have
    a mean normalized green of about 0.33-0.35 and blue under 0.37, so
    anything far from that is left out.
    """
    total = img.sum(axis=2) + 1e-6
    g = (img[:, :, 1] / total).mean()
    b = (img[:, :, 2] / total).mean()
    return g < 0.30 or g > 0.38 or b > 0.38

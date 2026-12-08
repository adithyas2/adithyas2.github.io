import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import io, img_as_ubyte, img_as_float
from extractFrames import extract_frames
from segmentPlant import segment_plant, is_night_photo


# -----------------------------------------------------------------------------
# Settings
# -----------------------------------------------------------------------------
VIDEO_DIR = "videos"
FRAME_DIR = "frames"
MASK_DIR = "masks"
AVG_N = 5   # how many photos to average at the start and end


def measure_mask(mask):
    """
    Leaf area = number of plant pixels.
    Height = distance in rows between the top and bottom plant pixel.
    Both are still in pixels, the ruler calibration to mm comes later.
    """
    area = int(mask.sum())

    rows = np.nonzero(mask.any(axis=1))[0]
    if len(rows) == 0:
        height = 0
    else:
        height = int(rows.max() - rows.min() + 1)

    return area, height


def growth_percent(values):
    # average a few photos at each end so one bad mask does not decide the
    # whole answer
    start = np.mean(values[:AVG_N])
    end = np.mean(values[-AVG_N:])
    if start == 0:
        return None
    return (end - start) / start * 100


def run_project(video_dir):
    # -----------------------
    # Step 1: one photo from every video
    # -----------------------
    frame_paths, video_names = extract_frames(video_dir, FRAME_DIR)
    if len(frame_paths) == 0:
        return

    os.makedirs(MASK_DIR, exist_ok=True)

    # -----------------------
    # Step 2: segment and measure every photo
    # -----------------------
    areas = []
    heights = []
    night = []
    for i, path in enumerate(frame_paths):
        img = img_as_float(io.imread(path))[:, :, :3]

        if is_night_photo(img):
            # infrared photo, no color, cannot be segmented by greenness
            areas.append(0)
            heights.append(0)
            night.append(1)
        else:
            mask, thresh = segment_plant(img)
            area, height = measure_mask(mask)
            areas.append(area)
            heights.append(height)
            night.append(0)

            io.imsave(os.path.join(MASK_DIR, f"mask_{i:04d}.png"),
                      img_as_ubyte(mask), check_contrast=False)

        print(f"Analyzed {i + 1}/{len(frame_paths)} photos")

    areas = np.array(areas)
    heights = np.array(heights)
    night = np.array(night)

    # -----------------------
    # Step 3: save the measurements for the report
    # -----------------------
    f = open("measurements.csv", "w")
    f.write("photo,video,night,area_px,height_px\n")
    for i in range(len(areas)):
        f.write(f"{i},{video_names[i]},{night[i]},{areas[i]},{heights[i]}\n")
    f.close()

    # night photos are left as gaps in the curves
    plot_areas = np.where(night == 1, np.nan, areas)
    plot_heights = np.where(night == 1, np.nan, heights)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(plot_areas)
    axes[0].set_title("Masked plant area")
    axes[0].set_xlabel("photo number")
    axes[0].set_ylabel("area (pixels)")
    axes[1].plot(plot_heights)
    axes[1].set_title("Plant height")
    axes[1].set_xlabel("photo number")
    axes[1].set_ylabel("height (pixels)")
    plt.tight_layout()
    plt.savefig("growth_curves.png")
    plt.close(fig)

    # -----------------------
    # Step 4: growth percentage (color photos only)
    # -----------------------
    print("Done!")
    print(f"{int(night.sum())} of {len(night)} photos were night (infrared) "
          f"photos and were left out")

    day_areas = areas[night == 0]
    day_heights = heights[night == 0]
    if len(day_areas) == 0:
        print("There were no color photos to measure.")
        return

    area_growth = growth_percent(day_areas)
    height_growth = growth_percent(day_heights)

    if area_growth is None:
        print("No plant was found in the first photos (masked area is 0),")
        print("so a growth percentage cannot be computed from the start.")
        print(f"Final masked area: {np.mean(day_areas[-AVG_N:]):.0f} pixels")
    else:
        print(f"Start area: {np.mean(day_areas[:AVG_N]):.0f} pixels, "
              f"end area: {np.mean(day_areas[-AVG_N:]):.0f} pixels")
        print(f"Growth percentage (masked area): {area_growth:.1f}%")
        print(f"Growth percentage (height): {height_growth:.1f}%")


# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_project(sys.argv[1])
    else:
        run_project(VIDEO_DIR)

"""
CS 566 final project - non-contact growth monitoring of a potted plant.

What this does, in order:
  1. pull out the photos: the two hourly timelapse files (record.h264 and
     "record.h264 2", Oct 14-17 and Oct 19-24), one photo from every clip of
     the old batch in videos/ (Nov 9-10), and one from every clip in the date
     folders 2026-11-29, 2026-11-30, 2026-12-01 next to this folder
  2. pixel ruler from the pot (it is exactly 3.5 inches across)
  3. segment the day photos (excess green + my Otsu, like the midterm)
  4. segment the night infrared photos (Otsu on brightness inside the area
     where the plant was during the day), and calibrate them to the day ones
  5. growth percentage + how many inches of new growth that is, and a
     straight line fit through the daily values (least squares)
  6. look up the expected growth rate in an online plant data set
  7. identify the plant with a pretrained model (BioCLIP)
  8. compare expected vs measured, print a summary

Run:  .venv/bin/python runFinal.py
"""
import os
import glob
import time
import datetime
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import io, img_as_float, img_as_ubyte

from extractFrames import (extract_frames, extract_date_folders, clip_time,
                           extract_timelapse)
from segmentPlant import (segment_plant, is_night_photo, plant_envelope,
                          segment_plant_night, is_colored_light)
from potRuler import median_frame, find_pot, draw_ruler, POT_WIDTH_IN
import growthDatabase
import plantID


# -----------------------------------------------------------------------------
# Settings
# -----------------------------------------------------------------------------
OLD_VIDEO_DIR = "videos"        # first batch (Nov 9-10), used for the midterm
OLD_FRAME_DIR = "frames"
NEW_PARENT_DIR = ".."           # the date folders are one level up
NEW_FRAME_DIR = "frames_new"
OUT_DIR = "results"
AVG_N = 5                       # photos averaged at the start / end (midterm)
SAME_TIME = (10, 14)            # "same time of day" window, 10am to 2pm
TRANSITION_N = 10               # photos each side of a day/night switch
                                # (clips are 1 min apart; timelapse uses 2,
                                # its photos are 1 hour apart)

# the two timelapse files, with the time printed on their first frame
TIMELAPSE = [
    ("../record.h264",   "frames_timelapse/oct14", "2026-10-14 23:25:54", "Oct14-17"),
    ("../record.h264 2", "frames_timelapse/oct19", "2026-10-19 11:27:28", "Oct19-24"),
]


# -----------------------------------------------------------------------------
# Terminal printing helpers (colors only work in a real terminal)
# -----------------------------------------------------------------------------
GREEN = "\033[92m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
RED = "\033[91m"
BOLD = "\033[1m"
DIM = "\033[2m"
END = "\033[0m"


def step(n, total, text):
    print()
    print(f"{BOLD}{CYAN}[{n}/{total}] {text}{END}")


def info(text):
    print(f"    {text}")


def found(text):
    print(f"    {GREEN}>> {text}{END}")


def progress(i, total, label, width=30):
    # simple text progress bar, overwritten on the same line
    frac = (i + 1) / total
    filled = int(width * frac)
    bar = "#" * filled + "-" * (width - filled)
    end = "\n" if i + 1 == total else ""
    print(f"\r    {label} [{bar}] {i + 1}/{total}", end=end, flush=True)


def fmt_pct(x):
    if x is None:
        return "  n/a"
    color = GREEN if x > 0 else RED
    return f"{color}{x:+.1f}%{END}"


# -----------------------------------------------------------------------------
# Measuring
# -----------------------------------------------------------------------------
def measure_mask(mask, rim_y):
    """
    area = number of plant pixels
    height = from the pot rim up to the highest plant pixel (in pixels).
    The midterm used the top-to-bottom extent of the mask, but the bottom of
    the mask moves around when a leaf hangs over the pot, the rim does not.
    """
    area = int(mask.sum())
    rows = np.nonzero(mask.any(axis=1))[0]
    if len(rows) == 0:
        return area, 0
    return area, int(rim_y - rows.min())


def growth_percent(start, end):
    if start == 0:
        return None
    return (end - start) / start * 100


def load_batch(frame_paths, batch_name):
    """check which photos are night photos and which have the grow light on"""
    night = []
    colored = []
    for i, p in enumerate(frame_paths):
        img = img_as_float(io.imread(p))[:, :, :3]
        n = is_night_photo(img)
        night.append(n)
        colored.append((not n) and is_colored_light(img))
        if (i + 1) % 50 == 0 or i + 1 == len(frame_paths):
            progress(i, len(frame_paths), f"{batch_name}: sorting day/night")
    return np.array(night), np.array(colored)


def night_calibration(night, areas, heights, n_side):
    """
    The infrared masks are not the same size as the color masks of the same
    plant (different light, different segmentation). The plant does not change
    in a few minutes, so at every switch between day and night photos compare
    the n_side photos before and after. ratio = night / day.
    """
    a_ratios = []
    h_ratios = []
    switches = np.nonzero(np.diff(night.astype(int)) != 0)[0]
    for s in switches:
        before = np.arange(max(0, s - n_side + 1), s + 1)
        after = np.arange(s + 1, min(len(night), s + 1 + n_side))
        day_idx = before if not night[s] else after
        night_idx = after if not night[s] else before
        if len(day_idx) < min(3, n_side) or len(night_idx) < min(3, n_side):
            continue
        a_day = np.median(areas[day_idx])
        h_day = np.median(heights[day_idx])
        if a_day == 0 or h_day == 0:
            continue
        a_ratios.append(np.median(areas[night_idx]) / a_day)
        h_ratios.append(np.median(heights[night_idx]) / h_day)
    if len(a_ratios) == 0:
        return 1.0, 1.0, 0
    return float(np.median(a_ratios)), float(np.median(h_ratios)), len(a_ratios)


def process_batch(frame_paths, times, names, batch_name, out_dir, n_side=TRANSITION_N):
    """segment + measure every photo of one batch (one camera setup)"""
    times = np.array(times)
    night, colored = load_batch(frame_paths, batch_name)
    day_idx = np.nonzero(~night & ~colored)[0]
    night_idx = np.nonzero(night)[0]
    info(f"{batch_name}: {len(day_idx)} color photos, {len(night_idx)} infrared photos")
    if colored.sum() > 0:
        info(f"{batch_name}: {colored.sum()} photos with the purple/blue grow light on, left out")

    # ---- day photos: excess green + Otsu (midterm method) ----
    areas = np.zeros(len(frame_paths))
    tops = np.zeros(len(frame_paths), dtype=int)   # top row of the plant
    day_masks = []
    for k, i in enumerate(day_idx):
        img = img_as_float(io.imread(frame_paths[i]))[:, :, :3]
        mask, _ = segment_plant(img)
        areas[i] = mask.sum()
        rows = np.nonzero(mask.any(axis=1))[0]
        tops[i] = rows.min() if len(rows) else -1
        if k % 5 == 0:
            day_masks.append(mask)      # every 5th one is enough for the envelope
        if (k + 1) % 25 == 0 or k + 1 == len(day_idx):
            progress(k, len(day_idx), f"{batch_name}: day segmentation  ")

    # ---- pixel ruler from the pot ----
    day_paths = [frame_paths[i] for i in day_idx]
    med = median_frame(day_paths)
    med_mask, _ = segment_plant(med)
    pot = find_pot(med, med_mask)
    if pot is None:
        raise RuntimeError(f"could not find the pot in {batch_name}")
    rows = np.nonzero(med_mask.any(axis=1))[0]
    ruler_path = os.path.join(out_dir, f"ruler_{batch_name}.png")
    draw_ruler(med, pot, ruler_path, int(rows.min()))
    found(f"pot rim {pot['width_px']:.0f} px wide = {POT_WIDTH_IN} in  ->  "
          f"{pot['px_per_in']:.1f} px per inch  (saved {ruler_path})")

    # ---- night photos: brightness Otsu inside the day envelope ----
    envelope = plant_envelope(day_masks)
    for k, i in enumerate(night_idx):
        img = img_as_float(io.imread(frame_paths[i]))[:, :, :3]
        mask, _ = segment_plant_night(img, envelope)
        areas[i] = mask.sum()
        rows = np.nonzero(mask.any(axis=1))[0]
        tops[i] = rows.min() if len(rows) else -1
        if k == len(night_idx) // 2:
            io.imsave(os.path.join(out_dir, f"night_mask_{batch_name}.png"),
                      img_as_ubyte(mask), check_contrast=False)
        if (k + 1) % 25 == 0 or k + 1 == len(night_idx):
            progress(k, len(night_idx), f"{batch_name}: night segmentation")

    heights_px = np.where(tops >= 0, pot["rim_y"] - tops, 0).astype(float)

    # empty masks (failed segmentation) are thrown out, like the 2 in the midterm
    ok = (areas > 0) & ~colored
    n_empty = ((areas == 0) & ~colored).sum()
    if n_empty > 0:
        info(f"{batch_name}: {n_empty} photos gave an empty mask, left out")

    # sanity check: inside one batch the plant only changes a little, so a
    # mask way bigger or smaller than the batch median is a segmentation
    # failure (sun glare, a leftover color cast, the mask leaking into the
    # window). Same for a mask that runs into the top edge of the photo.
    med_area = np.median(areas[ok])
    bad = ok & ((np.abs(areas - med_area) > 0.4 * med_area) | (tops == 0))
    if bad.sum() > 0:
        info(f"{batch_name}: {bad.sum()} photos with a mask far from the batch median, left out")
    ok = ok & ~bad

    # ---- calibrate night to day ----
    a_ratio, h_ratio, n_sw = night_calibration(night[ok], areas[ok], heights_px[ok], n_side)
    found(f"night/day calibration from {n_sw} day-night switches: "
          f"area x{a_ratio:.3f}, height x{h_ratio:.3f}")

    ppi = pot["px_per_in"]
    area_in2 = areas / ppi ** 2
    height_in = heights_px / ppi
    # night values turned into "what the day segmentation would have said"
    area_cal = np.where(night, area_in2 / a_ratio, area_in2)
    height_cal = np.where(night, height_in / h_ratio, height_in)

    return {
        "name": batch_name,
        "paths": frame_paths,
        "videos": np.array(names)[ok],
        "times": times[ok],
        "night": night[ok],
        "area_px": areas[ok],
        "height_px": heights_px[ok],
        "area_in2": area_cal[ok],
        "height_in": height_cal[ok],
        "pot": pot,
        "ratios": (a_ratio, h_ratio),
        "day_paths": day_paths,
        "med_mask": med_mask,
    }


def hour_of_day(t_hours):
    return np.array([datetime.datetime.fromtimestamp(t * 3600).hour for t in t_hours])


def to_date(t_hours):
    return datetime.datetime.fromtimestamp(t_hours * 3600)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def run_final():
    T = 8
    t_start = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f"{BOLD}{'=' * 72}{END}")
    print(f"{BOLD}  CS 566  |  Non-contact growth monitoring  |  final run{END}")
    print(f"{BOLD}{'=' * 72}{END}")

    # ---------------------------------------------------------------- step 1
    step(1, T, "Pulling out the photos (timelapse files + clips)")
    tl_batches = []
    for path, out, first_time, name in TIMELAPSE:
        if not os.path.exists(path):
            print(f"    {RED}!! {path} not found, skipping it{END}")
            continue
        paths, times = extract_timelapse(path, out, first_time)
        tl_batches.append((paths, times, [os.path.basename(path)] * len(paths), name))

    old_videos = sorted(n for n in os.listdir(OLD_VIDEO_DIR)
                        if n.lower().endswith((".mp4", ".mov", ".avi", ".m4v")))
    old_paths = sorted(glob.glob(os.path.join(OLD_FRAME_DIR, "frame_*.jpg")))
    if len(old_paths) != len(old_videos):
        old_paths, old_videos = extract_frames(OLD_VIDEO_DIR, OLD_FRAME_DIR)
    else:
        info(f"Nov 9-10 clips: {len(old_paths)} photos already in {OLD_FRAME_DIR}/")
    old_times = [clip_time(n) for n in old_videos]
    new_paths, new_videos = extract_date_folders(NEW_PARENT_DIR, NEW_FRAME_DIR)
    new_times = [clip_time(os.path.basename(n)) for n in new_videos]

    # ---------------------------------------------------------------- step 2-3
    # every batch is one camera setup, so each gets its own ruler and envelope
    step(2, T, "Timelapse batches: segmentation, pot ruler, night photos")
    batches = []
    for paths, times, names, name in tl_batches:
        batches.append(process_batch(paths, times, names, name, OUT_DIR, n_side=2))
    step(3, T, "Clip batches: segmentation, pot ruler, night photos")
    batches.append(process_batch(old_paths, old_times, old_videos, "Nov09-10", OUT_DIR))
    batches.append(process_batch(new_paths, new_times, new_videos, "Nov29-Dec01", OUT_DIR))
    first = batches[0]
    last = batches[-1]

    # save the table
    f = open(os.path.join(OUT_DIR, "measurements_final.csv"), "w")
    f.write("batch,video,time,night,area_px,height_px,area_in2,height_in\n")
    for b in batches:
        for i in range(len(b["times"])):
            f.write(f"{b['name']},{os.path.basename(str(b['videos'][i]))},"
                    f"{to_date(b['times'][i]):%Y-%m-%d %H:%M:%S},{int(b['night'][i])},"
                    f"{b['area_px'][i]:.0f},{b['height_px'][i]:.0f},"
                    f"{b['area_in2'][i]:.3f},{b['height_in'][i]:.3f}\n")
    f.close()

    # ---------------------------------------------------------------- step 4
    step(4, T, "Growth over the whole span")
    t_all = np.concatenate([b["times"] for b in batches])
    a_all = np.concatenate([b["area_in2"] for b in batches])
    h_all = np.concatenate([b["height_in"] for b in batches])
    n_all = np.concatenate([b["night"] for b in batches])
    order = np.argsort(t_all)
    t_all, a_all, h_all, n_all = t_all[order], a_all[order], h_all[order], n_all[order]
    span_days = (t_all[-1] - t_all[0]) / 24.0
    info(f"{len(t_all)} photos from {to_date(t_all[0]):%b %d %H:%M} to "
         f"{to_date(t_all[-1]):%b %d %H:%M}  ({span_days:.1f} days)")
    for b in batches:
        info(f"   {b['name']:<12} {len(b['times']):>5} photos   median height "
             f"{np.median(b['height_in']):.2f} in, area {np.median(b['area_in2']):.1f} in2")

    results = {}

    # (a) midterm method: first 5 vs last 5 photos (night ones calibrated)
    results["first/last 5 photos"] = (
        np.mean(a_all[:AVG_N]), np.mean(a_all[-AVG_N:]),
        np.mean(h_all[:AVG_N]), np.mean(h_all[-AVG_N:]),
        (t_all[-1] - t_all[0]) / 24.0)

    # (b) same time of day, color photos only (lighting is the biggest error)
    vals = []
    for b in [first, last]:
        hrs = hour_of_day(b["times"])
        sel = (~b["night"]) & (hrs >= SAME_TIME[0]) & (hrs < SAME_TIME[1])
        vals.append((np.median(b["area_in2"][sel]), np.median(b["height_in"][sel]),
                     np.median(b["times"][sel]), sel.sum()))
    results[f"same time of day ({SAME_TIME[0]}am-{SAME_TIME[1] - 12}pm)"] = (
        vals[0][0], vals[1][0], vals[0][1], vals[1][1],
        (vals[1][2] - vals[0][2]) / 24.0)

    # (c) every photo of the first and last batch, day + calibrated night, median
    results["all photos, day + night"] = (
        np.median(first["area_in2"]), np.median(last["area_in2"]),
        np.median(first["height_in"]), np.median(last["height_in"]),
        (np.median(last["times"]) - np.median(first["times"])) / 24.0)

    # (d) line fit (least squares) through one median value per day, over
    # every batch. The batches have very different numbers of photos (60 vs
    # 2189), one point per day stops the big batches from taking over the fit.
    day_num = np.floor((t_all - t_all[0]) / 24.0)
    d_t = []
    d_a = []
    d_h = []
    for d in np.unique(day_num):
        sel = day_num == d
        if sel.sum() < 3:
            continue
        d_t.append(np.median(t_all[sel]))
        d_a.append(np.median(a_all[sel]))
        d_h.append(np.median(h_all[sel]))
    d_t = np.array(d_t)
    d_a = np.array(d_a)
    d_h = np.array(d_h)
    x_days = (d_t - t_all[0]) / 24.0
    h_fit = np.polyfit(x_days, d_h, 1)     # [slope in/day, intercept]
    a_fit = np.polyfit(x_days, d_a, 1)
    # how well the line fits, R^2
    h_r2 = 1 - np.sum((d_h - np.polyval(h_fit, x_days)) ** 2) / np.sum((d_h - d_h.mean()) ** 2)
    a_r2 = 1 - np.sum((d_a - np.polyval(a_fit, x_days)) ** 2) / np.sum((d_a - d_a.mean()) ** 2)
    x_end = (t_all[-1] - t_all[0]) / 24.0
    results["line fit (daily medians)"] = (
        np.polyval(a_fit, 0), np.polyval(a_fit, x_end),
        np.polyval(h_fit, 0), np.polyval(h_fit, x_end), x_end)

    print()
    print(f"    {'method':<30}{'area start':>11}{'area end':>10}{'growth':>10}"
          f"{'height':>9}{'end':>7}{'growth':>10}")
    print(f"    {DIM}{'-' * 87}{END}")
    for name, (a0, a1, h0, h1, d) in results.items():
        print(f"    {name:<30}{a0:>8.1f}in2{a1:>7.1f}in2{fmt_pct(growth_percent(a0, a1)):>19}"
              f"{h0:>7.2f}in{h1:>5.2f}in{fmt_pct(growth_percent(h0, h1)):>19}")
    print()
    found(f"line fit, height: {h_fit[0] * 7:.3f} in/week   (R^2 = {h_r2:.2f}, {len(d_t)} days)")
    found(f"line fit, area:   {a_fit[0] * 7:.3f} in2/week  (R^2 = {a_r2:.2f})")

    # the line fit uses every day of data, so it is the main answer
    best = "line fit (daily medians)"
    a0, a1, h0, h1, d = results[best]
    area_growth = growth_percent(a0, a1)
    height_growth = growth_percent(h0, h1)
    new_height = h1 - h0
    new_area = a1 - a0
    weeks = d / 7.0
    measured_weekly = h_fit[0] * 7
    found(f"best estimate ({best}): height {height_growth:+.1f}%  =  "
          f"{new_height:+.2f} in of new growth over {d:.1f} days")

    # plot: every photo as a dot, daily medians as big dots, and the fit line
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    colors = ["tab:purple", "tab:green", "tab:blue", "tab:orange"]
    for k, b in enumerate(batches):
        dts = np.array([to_date(t) for t in b["times"]])
        dn = b["night"]
        col = colors[k % len(colors)]
        axes[0].plot(dts[~dn], b["area_in2"][~dn], ".", ms=2, color=col,
                     label=f"{b['name']} day")
        axes[0].plot(dts[dn], b["area_in2"][dn], ".", ms=2, color="gray",
                     label="night (calibrated)" if k == 0 else None)
        axes[1].plot(dts[~dn], b["height_in"][~dn], ".", ms=2, color=col)
        axes[1].plot(dts[dn], b["height_in"][dn], ".", ms=2, color="gray")
    d_dates = [to_date(t) for t in d_t]
    axes[0].plot(d_dates, d_a, "ko", ms=4, label="daily median")
    axes[1].plot(d_dates, d_h, "ko", ms=4)
    line_t = np.array([0, x_end])
    line_dates = [to_date(t_all[0] + x * 24) for x in line_t]
    axes[0].plot(line_dates, np.polyval(a_fit, line_t), "r-", lw=2,
                 label=f"fit: {a_fit[0] * 7:.2f} in2/week (R2={a_r2:.2f})")
    axes[1].plot(line_dates, np.polyval(h_fit, line_t), "r-", lw=2,
                 label=f"fit: {h_fit[0] * 7:.3f} in/week (R2={h_r2:.2f})")
    axes[0].set_ylabel("leaf area (sq in)")
    axes[1].set_ylabel("height above rim (in)")
    axes[0].set_title(f"Plant growth, {to_date(t_all[0]):%b %d} to {to_date(t_all[-1]):%b %d}"
                      " (pixel ruler from the 3.5 in pot)")
    axes[0].legend(markerscale=4, fontsize=8, loc="upper left")
    axes[1].legend(fontsize=8, loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "growth_curves_final.png"), dpi=120)
    plt.close(fig)

    # ---------------------------------------------------------------- step 5
    step(5, T, "Looking for a plant growth-rate database")
    plants = growthDatabase.load_database()
    found(f"database found: {growthDatabase.DB_NAME}")
    info(f"url: {growthDatabase.DB_URL}")
    counts = growthDatabase.rate_table(plants)
    info(f"{len(plants)} plants: {counts['slow']} slow, {counts['moderate']} moderate, "
         f"{counts['fast']} fast growers")
    info(f"growth classes -> inches/week using {growthDatabase.RATE_SOURCE}")
    for c in ["slow", "moderate", "fast"]:
        lo, hi = growthDatabase.weekly_rate(c)
        info(f"   {c:<9} {lo:.2f} - {hi:.2f} in/week")

    # ---------------------------------------------------------------- step 6
    step(6, T, "Identifying the plant")
    found(f"model: {plantID.MODEL_NAME}")
    info("zero-shot: compares the photo to the name of every plant in the database")
    labels = []
    label_ids = []
    for p in plants:
        sci = growthDatabase.scientific_name(p)
        lab = sci if sci else p["typeName"]
        # a few plants share a species name (e.g. two Peperomia obtusifolia
        # entries), only score each name once
        if lab in labels:
            label_ids[labels.index(lab)].append(p["id"])
        else:
            labels.append(lab)
            label_ids.append([p["id"]])

    # 10 color photos from each batch, cropped to the plant mask box
    id_paths = []
    crops = []
    for b in batches:
        pick = b["day_paths"][::max(1, len(b["day_paths"]) // 10)][:10]
        for p in pick:
            img = img_as_float(io.imread(p))[:, :, :3]
            m, _ = segment_plant(img)
            ys, xs = np.nonzero(m)
            if len(ys) == 0:
                continue
            crops.append((max(0, xs.min() - 15), max(0, ys.min() - 15),
                          xs.max() + 15, ys.max() + 15))
            id_paths.append(p)
    info(f"running on {len(id_paths)} cropped day photos ...")
    top = plantID.identify_plant(id_paths, labels, crops=crops, top_k=5)

    print()
    for rank, (i, pr) in enumerate(top):
        bar = "#" * int(round(pr * 40))
        name = labels[i]
        p = growthDatabase.find_plant(plants, label_ids[i][-1])
        common = p["typeName"]
        mark = f"{GREEN}<-{END}" if rank == 0 else ""
        print(f"    {rank + 1}. {name:<28} {DIM}({common}){END:<4} {pr * 100:5.1f}% "
              f"{YELLOW}{bar}{END} {mark}")

    best_i = top[0][0]
    ids = label_ids[best_i]
    # if there are a few entries, take the most specific one (species in the id)
    species = labels[best_i].split()[-1].lower()
    plant_id = ids[-1]
    for pid in ids:
        if species in pid:
            plant_id = pid
    plant = growthDatabase.find_plant(plants, plant_id)
    predicted = labels[best_i]
    is_peperomia = "peperomia" in predicted.lower()
    if is_peperomia:
        found(f"model says {predicted} ({plant['typeName']})  -  matches the known "
              f"plant (Peperomia), CORRECT")
    else:
        print(f"    {RED}!! model says {predicted}, but the plant is a Peperomia{END}")
        # use the real plant for the comparison anyway
        plant = growthDatabase.find_plant(plants, "peperomia-obtusifolia")

    # ---------------------------------------------------------------- step 7
    step(7, T, "Expected vs measured growth")
    g_class = plant["growthRate"]
    lo, hi = growthDatabase.weekly_rate(g_class)
    info(f"database entry '{plant['id']}': growth rate = {g_class}  ->  "
         f"{lo:.2f} - {hi:.2f} in/week expected")
    info(f"measured (line fit): {new_height:+.2f} in over {weeks:.1f} weeks  ->  "
         f"{measured_weekly:.2f} in/week")
    if measured_weekly < lo:
        verdict = "SLOWER than expected"
        vcol = RED
    elif measured_weekly > hi:
        verdict = "FASTER than expected"
        vcol = YELLOW
    else:
        verdict = "WITHIN the expected range"
        vcol = GREEN
    mid = (lo + hi) / 2
    pct_of_expected = measured_weekly / mid * 100 if mid > 0 else 0
    # how far outside the range it is (0% if it is inside the range)
    if measured_weekly < lo:
        gap = (lo - measured_weekly) / lo * 100
        gap_txt = f"{gap:.0f}% under the range"
    elif measured_weekly > hi:
        gap = (measured_weekly - hi) / hi * 100
        gap_txt = f"{gap:.0f}% over the range"
    else:
        gap_txt = "inside the range"
    info(f"expected middle of range: {mid:.2f} in/week")
    info(f"actual / expected = {measured_weekly:.2f} / {mid:.2f} = {pct_of_expected:.0f}%")
    found(f"{verdict}: actual is {pct_of_expected:.0f}% of expected "
          f"({pct_of_expected - 100:+.0f}%), {gap_txt}")

    # ---------------------------------------------------------------- step 8
    step(8, T, "Summary")
    W = 72

    def line(label, value, color=""):
        txt = f"  {label:<28}{value}"
        pad = W - len(txt)
        print(f"{BOLD}|{END}{color}{txt}{END}{' ' * max(0, pad)}{BOLD}|{END}")

    def rule(ch="-"):
        print(f"{BOLD}+{ch * W}+{END}")

    def title(t):
        print(f"{BOLD}|{CYAN}{t.center(W)}{END}{BOLD}|{END}")

    print()
    rule("=")
    title("PEPEROMIA GROWTH REPORT")
    rule("=")
    line("Span", f"{to_date(t_all[0]):%b %d} -> {to_date(t_all[-1]):%b %d %Y}  ({span_days:.1f} days)")
    line("Photos analyzed", f"{len(t_all)}  ({int((~n_all).sum())} color, {int(n_all.sum())} infrared)")
    ppis = [b["pot"]["px_per_in"] for b in batches]
    line("Batches", f"{len(batches)}  ({len(tl_batches)} timelapse, {len(batches) - len(tl_batches)} clip sets)")
    line("Pixel ruler (3.5 in pot)", f"{min(ppis):.1f} - {max(ppis):.1f} px/in per batch")
    rule()
    title("MEASURED")
    rule()
    line("Height above rim (fit)", f"{h0:.2f} in  ->  {h1:.2f} in")
    line("Height growth", f"{height_growth:+.1f}%   ({new_height:+.2f} in new growth)", GREEN)
    line("Leaf area (fit)", f"{a0:.1f} in2  ->  {a1:.1f} in2")
    line("Area growth", f"{area_growth:+.1f}%   ({new_area:+.1f} in2 new leaf area)", GREEN)
    line("Measured rate (line fit)", f"{measured_weekly:.2f} in/week  (R^2 {h_r2:.2f})")
    rule()
    title("PLANT ID + DATABASE")
    rule()
    line("ID model", "BioCLIP (imageomics/bioclip)")
    line("Prediction", f"{predicted}  ({top[0][1] * 100:.0f}%)")
    line("Known plant", "Peperomia" + ("  -> verified" if is_peperomia else "  -> MISMATCH"),
         GREEN if is_peperomia else RED)
    line("Growth database", "Plantfolio (980 plants)")
    line("Expected rate", f"{g_class}: {lo:.2f} - {hi:.2f} in/week (mid {mid:.2f})")
    line("Actual vs expected", f"{pct_of_expected:.0f}% of expected  ({gap_txt})", vcol)
    rule()
    line("VERDICT", verdict, vcol + BOLD)
    rule("=")
    print()
    info(f"saved: {OUT_DIR}/measurements_final.csv, {OUT_DIR}/growth_curves_final.png,")
    info(f"       {OUT_DIR}/ruler_<batch>.png (one per batch), night masks")
    info(f"done in {(time.time() - t_start) / 60:.1f} minutes")


if __name__ == "__main__":
    run_final()

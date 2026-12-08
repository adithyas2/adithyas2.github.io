import os
import datetime
import cv2


def extract_frames(video_dir, out_dir):
    """
    Take one frame (the first one) from every video in a folder.

    The camera saves the day as many short clips, and the file names start
    with the time stamp of the clip, so sorting the names puts them in time
    order.

    Parameters
    ----------
    video_dir : str
        Folder with the plant video clips.
    out_dir : str
        Folder where the frames are saved as frame_0000.jpg, frame_0001.jpg ...

    Returns
    -------
    frame_paths : list of str
        Paths of the saved images, in time order.
    video_names : list of str
        Name of the video each image came from.
    """
    os.makedirs(out_dir, exist_ok=True)

    video_list = []
    for name in sorted(os.listdir(video_dir)):
        if name.lower().endswith((".mp4", ".mov", ".avi", ".m4v")):
            video_list.append(name)
    print(f"Found {len(video_list)} videos in {video_dir}")

    frame_paths = []
    video_names = []
    for i, name in enumerate(video_list):
        cap = cv2.VideoCapture(os.path.join(video_dir, name))
        ok, frame = cap.read()
        cap.release()

        if not ok:
            print("Could not read a frame from", name, "- skipping it")
            continue

        # the videos are big, shrink so the later steps are not slow
        H, W = frame.shape[:2]
        max_width = 800
        if W > max_width:
            scale = max_width / W
            frame = cv2.resize(frame, (max_width, int(H * scale)),
                               interpolation=cv2.INTER_AREA)

        path = os.path.join(out_dir, f"frame_{len(frame_paths):04d}.jpg")
        cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        frame_paths.append(path)
        video_names.append(name)

        if (i + 1) % 100 == 0:
            print(f"Extracted a photo from {i + 1}/{len(video_list)} videos")

    print(f"Saved {len(frame_paths)} images to {out_dir}")
    return frame_paths, video_names


def clip_time(name):
    """
    The clip names start with the time the clip began, in milliseconds since
    1970 (e.g. 1795995179773-63978-allday.mp4). Returns it in hours so the
    growth can be plotted against real time instead of photo number.
    """
    try:
        ms = int(name.split("-")[0])
    except ValueError:
        return None
    return ms / 1000.0 / 3600.0


def extract_date_folders(parent_dir, out_dir):
    """
    The newer footage was copied off the memory card into one folder per day
    (2026-11-29, 2026-11-30, ...). Go through each date folder in order and
    take the first frame of every clip, same as extract_frames.

    Files that start with "." are skipped, the camera leaves a hidden half
    written clip behind when the card is pulled out while recording.

    Returns
    -------
    frame_paths : list of str
    video_names : list of str   ("date/clipname")
    """
    os.makedirs(out_dir, exist_ok=True)

    date_folders = []
    for name in sorted(os.listdir(parent_dir)):
        full = os.path.join(parent_dir, name)
        # folders named like 2026-11-29
        if os.path.isdir(full) and len(name) == 10 and name[4] == "-" and name[7] == "-":
            date_folders.append(name)
    print(f"Found {len(date_folders)} date folders: {', '.join(date_folders)}")

    frame_paths = []
    video_names = []
    for day in date_folders:
        day_dir = os.path.join(parent_dir, day)
        clips = []
        for name in sorted(os.listdir(day_dir)):
            if name.startswith("."):
                continue
            if name.lower().endswith((".mp4", ".mov", ".avi", ".m4v")):
                clips.append(name)
        print(f"  {day}: {len(clips)} clips")
        os.makedirs(os.path.join(out_dir, day), exist_ok=True)

        for i, name in enumerate(clips):
            path = os.path.join(out_dir, day, f"frame_{len(frame_paths):04d}.jpg")
            # already pulled out on an earlier run, no need to decode again
            if os.path.exists(path):
                frame_paths.append(path)
                video_names.append(day + "/" + name)
                continue

            cap = cv2.VideoCapture(os.path.join(day_dir, name))
            ok, frame = cap.read()
            cap.release()
            if not ok:
                print("  Could not read a frame from", name, "- skipping it")
                continue

            H, W = frame.shape[:2]
            max_width = 800
            if W > max_width:
                scale = max_width / W
                frame = cv2.resize(frame, (max_width, int(H * scale)),
                                   interpolation=cv2.INTER_AREA)

            cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            frame_paths.append(path)
            video_names.append(day + "/" + name)

            if (i + 1) % 200 == 0:
                print(f"  {day}: extracted {i + 1}/{len(clips)}")

    print(f"Saved {len(frame_paths)} new images to {out_dir}")
    return frame_paths, video_names


def extract_timelapse(video_path, out_dir, first_time, minutes_apart=60):
    """
    The camera's timelapse mode saves one raw .h264 file where every frame is
    one photo, taken once an hour. A raw h264 stream has no time stamps in it,
    so the time of each frame is worked out from the time printed on the first
    frame (read off the picture by eye) plus 1 hour per frame.

    Parameters
    ----------
    video_path : str
    out_dir : str
    first_time : str, like "2026-10-14 23:25:54"
    minutes_apart : int, time between the timelapse frames

    Returns
    -------
    frame_paths : list of str
    times : list of float, hours since 1970 (same unit as clip_time)
    """
    os.makedirs(out_dir, exist_ok=True)
    t0 = datetime.datetime.strptime(first_time, "%Y-%m-%d %H:%M:%S").timestamp() / 3600.0

    cap = cv2.VideoCapture(video_path)
    frame_paths = []
    times = []
    k = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        H, W = frame.shape[:2]
        if W > 800:
            frame = cv2.resize(frame, (800, int(H * 800 / W)),
                               interpolation=cv2.INTER_AREA)
        path = os.path.join(out_dir, f"frame_{k:04d}.jpg")
        cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        frame_paths.append(path)
        times.append(t0 + k * minutes_apart / 60.0)
        k += 1
    cap.release()
    print(f"  {os.path.basename(video_path)}: {k} timelapse photos -> {out_dir}")
    return frame_paths, times

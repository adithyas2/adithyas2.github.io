# Non-Contact Growth Monitoring for Greenhouse Plants (CS 566, Fall 2026)

Measures how much a potted Peperomia grows from a fixed camera, without touching it.

## Files
- `runFinal.py` - the final pipeline (run this). About 3 minutes.
- `extractFrames.py` - pulls one photo per camera clip and every frame of the hourly timelapse files.
- `segmentPlant.py` - day segmentation (Gaussian, excess green, hand-written Otsu, opening, small-blob removal) and night (infrared) segmentation inside a plant envelope.
- `potRuler.py` - finds the 3.5 in pot with Sobel edges and line fits and turns pixels into inches.
- `plantID.py` - BioCLIP zero-shot plant identification.
- `growthDatabase.py` - downloads the Plantfolio plant data set and converts growth classes to inches per week.
- `runProject.py` - the midterm pipeline (first batch only, pixels only).
- `results/` - the output of the last run (terminal output, measurement table).

## Running it
```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python runFinal.py
```
The raw footage (about 14 GB) is not included. The script expects:
- `videos/` - camera clips from Nov 9-10
- `../2026-11-29`, `../2026-11-30`, `../2026-12-01` - camera clips in date folders one level up
- `../record.h264` and `../record.h264 2` - the hourly timelapse files

Frames already extracted into `frames/`, `frames_new/` and `frames_timelapse/` are reused.
The first run downloads BioCLIP (about 600 MB) from Hugging Face and the plant data set from GitHub.

#!/usr/bin/env python3
"""Find the slide or shared screen in a picture or a short clip, and crop to it.

How it works:
1. Florence-2 is asked to locate "a slide or a shared screen" (on the picture, or on 8 frames of the clip).
2. The box is snapped to the nearest real edge in the pixels, because the model's boxes are a few pixels off.
3. The cropped area is checked: a slide or screen has text in it and is not mostly people. If the check fails,
   the answer is "nothing found".
4. A picture becomes a cropped PNG. A clip of slides becomes one PNG per slide. A clip of a shared screen
   becomes a cropped video.

Use it from the web page (run.sh) or directly:  .venv/bin/python cropper.py samples/slide.mp4
"""
from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
import threading
from pathlib import Path

MODEL = "florence-community/Florence-2-large"
PHRASE = "a slide or a shared screen"
GROUNDING, DETECT, READ_TEXT = "<CAPTION_TO_PHRASE_GROUNDING>", "<OD>", "<OCR>"

MAX_SECONDS = 60       # only this much of a clip is used
FRAMES_CHECKED = 8     # frames of a clip that Florence-2 looks at
MIN_SHARE = 0.15       # a box smaller than this share of the picture is not a slide or screen
WHOLE_SHARE = 0.93     # a box larger than this means the picture is already just the slide or screen
SAME_LAYOUT = 0.03     # boxes closer than this share of the picture count as the same layout
EDGE_STRENGTH = 12     # brightness step (0-255) that counts as a real edge when snapping
MIN_TEXT = 30          # characters of text a slide or screen must have
MAX_PEOPLE = 0.15      # share of the cropped area that may be people
PEOPLE = {"person", "man", "woman", "boy", "girl", "human face", "human head"}

SAMPLE_FPS = 2         # how often the cropped area is compared with itself over time
THUMB = (160, 90)
PIXEL_CHANGED = 24     # brightness change (0-255) that counts as a changed pixel
SLIDE_CHANGE = 2.0     # percent of pixels that change when the slide changes
SMALL_CHANGE = 0.1     # percent of pixels that change when a cursor moves or a menu opens
BUSY_RATE = 0.04       # share of moments with small changes above which a clip is a screenshare
MAX_SLIDES = 30


class NotMedia(Exception):
    """The file is neither a picture nor a video that can be read."""


# ---------------------------------------------------------------- Florence-2

_model = None
_model_lock = threading.Lock()


def load():
    """Load Florence-2 once. The first run downloads it (about 1.6 GB) from Hugging Face."""
    global _model
    with _model_lock:
        if _model is None:
            try:  # use the computer's own certificate store, so the download works behind a company proxy
                import truststore
                truststore.inject_into_ssl()
            except ImportError:
                pass
            import torch
            from transformers import AutoProcessor, Florence2ForConditionalGeneration

            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
            processor = AutoProcessor.from_pretrained(MODEL)
            model = Florence2ForConditionalGeneration.from_pretrained(MODEL).to(device).eval()
            _model = (torch, processor, model, device)
    return _model


def ask(image, task: str, text: str = "", max_new_tokens: int = 256):
    torch, processor, model, device = load()
    inputs = processor(text=task + text, images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        ids = model.generate(**inputs, max_new_tokens=max_new_tokens, num_beams=3, do_sample=False)
    decoded = processor.batch_decode(ids, skip_special_tokens=False)[0]
    return processor.post_process_generation(decoded, task=task, image_size=image.size)[task]


def candidate(image):
    """Where Florence-2 sees a slide or shared screen: (box, fills_the_picture), or None."""
    width, height = image.size
    inside, whole = [], False
    for x1, y1, x2, y2 in ask(image, GROUNDING, PHRASE)["bboxes"]:
        share = max(0.0, x2 - x1) * max(0.0, y2 - y1) / (width * height)
        if share > WHOLE_SHARE:
            whole = True
        elif share >= MIN_SHARE:
            inside.append((share, (x1, y1, x2, y2)))
    if inside:
        return max(inside)[1], False
    if whole:
        return (0, 0, width, height), True
    return None


def check(image) -> str | None:
    """Why this cropped area is not a slide or screen, or None when it looks like one."""
    width, height = image.size
    found = ask(image, DETECT)
    people = sum((b[2] - b[0]) * (b[3] - b[1]) for b, label in zip(found["bboxes"], found["labels"])
                 if label in PEOPLE) / (width * height)
    if people > MAX_PEOPLE:
        return "The closest area is mostly people, so it looks like a camera picture and not a slide or screen."
    if len(ask(image, READ_TEXT, max_new_tokens=64).strip()) < MIN_TEXT:
        return "The closest area has almost no text in it, so it does not look like a slide or screen."
    return None


# ---------------------------------------------------------------- boxes

def snap(image, box) -> tuple[int, int, int, int]:
    """Move each side of the box to the strongest straight edge near it. Returns x1, y1, x2, y2."""
    import numpy as np

    gray = np.asarray(image.convert("L"), dtype=np.int16)
    height, width = gray.shape
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)

    # strength[i] is the edge between line i-1 and line i. The median along the line means more than half of
    # the line must change, so a row of text does not count but the border of a slide does.
    rows = np.concatenate([[0], np.median(np.abs(np.diff(gray[:, x1:x2], axis=0)), axis=1)])
    cols = np.concatenate([[0], np.median(np.abs(np.diff(gray[y1:y2, :], axis=1)), axis=0)])

    def move(strength, guess: int, limit: int) -> int:
        reach = max(8, round(0.025 * limit))
        low, high = max(1, guess - reach), min(limit - 1, guess + reach)
        if low <= high:
            best = low + int(strength[low:high + 1].argmax())
            if strength[best] >= EDGE_STRENGTH:
                return best
        if guess - reach <= 0:
            return 0
        if guess + reach >= limit:
            return limit
        return guess

    return move(cols, x1, width), move(rows, y1, height), move(cols, x2, width), move(rows, y2, height)


def same(a, b, width: int, height: int) -> bool:
    limits = (width, height, width, height)
    return all(abs(p - q) <= SAME_LAYOUT * limit for p, q, limit in zip(a, b, limits))


def most_common(found: list, width: int, height: int) -> list[int]:
    """The indexes of the frames that share the most common box."""
    groups: list[list[int]] = []
    for index, hit in enumerate(found):
        if hit is None:
            continue
        for members in groups:
            if same(found[members[0]][0], hit[0], width, height):
                members.append(index)
                break
        else:
            groups.append([index])
    return max(groups, key=len) if groups else []


# ---------------------------------------------------------------- ffmpeg

def run(cmd: list[str], binary: bool = False):
    done = subprocess.run(cmd, capture_output=True, text=not binary)
    if done.returncode:
        error = done.stderr if isinstance(done.stderr, str) else done.stderr.decode(errors="replace")
        raise RuntimeError(f"{cmd[0]} failed: {error[-600:]}")
    return done.stdout


def video_info(path: Path) -> dict:
    try:
        info = json.loads(run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]))
        picture = next(s for s in info["streams"] if s["codec_type"] == "video")
        return {"width": int(picture["width"]), "height": int(picture["height"]),
                "seconds": float(info["format"]["duration"]),
                "audio": any(s["codec_type"] == "audio" for s in info["streams"])}
    except (RuntimeError, StopIteration, KeyError, ValueError) as error:
        raise NotMedia("This file is not a picture or a video that can be read.") from error


def grab(video: Path, second: float, target: Path, crop: str | None = None) -> None:
    run(["ffmpeg", "-v", "error", "-y", "-ss", f"{second:.3f}", "-i", str(video), "-frames:v", "1",
         *(["-vf", crop] if crop else []), "-q:v", "3", str(target)])


def changes(video: Path, crop: str, seconds: float):
    """Small gray pictures of the cropped area over time, and the percent of pixels that change at each step."""
    import numpy as np

    width, height = THUMB
    raw = run(["ffmpeg", "-v", "error", "-t", f"{seconds:.3f}", "-i", str(video), "-vf",
               f"fps={SAMPLE_FPS},{crop},scale={width}:{height},format=gray", "-f", "rawvideo", "-"], binary=True)
    thumbs = np.frombuffer(raw, np.uint8).reshape(-1, height, width).astype(np.int16)
    changed = (np.abs(np.diff(thumbs, axis=0)) > PIXEL_CHANGED).mean(axis=(1, 2)) * 100
    return thumbs, changed


def slide_moments(thumbs, changed) -> list[float]:
    """One moment (in seconds) for each different slide that stays on screen for at least a second."""
    import numpy as np

    cuts = [0] + [i + 1 for i, c in enumerate(changed) if c >= SLIDE_CHANGE] + [len(thumbs)]
    kept: list[int] = []
    for start, end in zip(cuts, cuts[1:]):
        if end - start < SAMPLE_FPS:
            continue
        middle = (start + end - 1) // 2
        if all((np.abs(thumbs[middle] - thumbs[k]) > PIXEL_CHANGED).mean() * 100 >= SLIDE_CHANGE for k in kept):
            kept.append(middle)
    if not kept:
        kept = [len(thumbs) // 2]
    return [k / SAMPLE_FPS for k in kept[:MAX_SLIDES]]


# ---------------------------------------------------------------- the two workflows

def nothing(result: dict, reason: str = "") -> dict:
    result.update(found=False, message="No slide or shared screen was found in this file.", reason=reason)
    return result


def process_image(image, out: Path, result: dict, step) -> dict:
    width, height = image.size
    result["source"] = {"type": "image", "width": width, "height": height}
    image.save(out / "frame.jpg", quality=88)
    result["preview"] = "frame.jpg"

    step("Looking for a slide or shared screen")
    hit = candidate(image)
    if hit is None:
        return nothing(result)
    box, whole = hit
    x1, y1, x2, y2 = (0, 0, width, height) if whole else snap(image, box)
    cropped = image.crop((x1, y1, x2, y2))
    step("Checking what was found")
    reason = check(cropped)
    if reason:
        return nothing(result, reason)

    cropped.save(out / "cropped.png")
    result.update(found=True, kind="image", box={"x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1},
                  outputs=[{"file": "cropped.png", "type": "image", "label": "Cropped picture"}])
    result["message"] = ("The whole picture is already the slide or shared screen, so nothing was cut away."
                         if whole else "Found a slide or shared screen and cropped the picture to it.")
    return result


def process_video(video: Path, out: Path, mode: str, result: dict, step) -> dict:
    from PIL import Image

    info = video_info(video)
    width, height = info["width"], info["height"]
    seconds = min(info["seconds"], MAX_SECONDS)
    result["source"] = {"type": "video", "width": width, "height": height, "seconds": round(info["seconds"], 1)}
    if info["seconds"] > MAX_SECONDS + 0.5:
        result["notes"].append(f"The clip is {info['seconds']:.0f} seconds long. Only the first {MAX_SECONDS} were used.")

    frames = out / "_frames"
    frames.mkdir()
    found = []
    for index in range(FRAMES_CHECKED):
        step(f"Looking for a slide or shared screen (frame {index + 1} of {FRAMES_CHECKED})")
        target = frames / f"{index}.jpg"
        try:
            grab(video, (index + 0.5) * seconds / FRAMES_CHECKED, target)
        except RuntimeError as error:  # ffprobe accepts some files, such as plain text, that have no real frames
            raise NotMedia("This file is not a picture or a video that can be read.") from error
        found.append(candidate(Image.open(target).convert("RGB")))

    members = most_common(found, width, height)
    chosen = members[len(members) // 2] if members else FRAMES_CHECKED // 2
    shutil.copy(frames / f"{chosen}.jpg", out / "frame.jpg")
    result["preview"] = "frame.jpg"
    frame = Image.open(out / "frame.jpg").convert("RGB")
    shutil.rmtree(frames)
    if not members:
        return nothing(result)

    whole = sum(found[i][1] for i in members) * 2 > len(members)
    if whole:
        x1, y1, x2, y2 = 0, 0, width, height
    else:
        median = [statistics.median(found[i][0][side] for i in members) for side in range(4)]
        x1, y1, x2, y2 = snap(frame, median)
    x2, y2 = x2 - (x2 - x1) % 2, y2 - (y2 - y1) % 2  # video sizes must be even
    step("Checking what was found")
    reason = check(frame.crop((x1, y1, x2, y2)))
    if reason:
        return nothing(result, reason)
    if len(members) < FRAMES_CHECKED:
        result["notes"].append(f"The layout changes during the clip. The crop follows the layout seen in "
                               f"{len(members)} of the {FRAMES_CHECKED} frames that were checked.")
    if whole:
        result["notes"].append("The slide or shared screen already fills the whole picture, so nothing was cut away.")
    crop = f"crop={x2 - x1}:{y2 - y1}:{x1}:{y1}"
    result.update(found=True, box={"x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1}, outputs=[])

    step("Watching how the area changes over time")
    thumbs, changed = changes(video, crop, seconds)
    if mode == "auto":
        busy = sum(SMALL_CHANGE <= c < SLIDE_CHANGE for c in changed) / max(1, len(changed))
        mode = "screenshare" if busy >= BUSY_RATE else "slide"
        result["decided"] = "auto"
    result["kind"] = mode

    if mode == "slide":
        moments = slide_moments(thumbs, changed)
        for number, moment in enumerate(moments, 1):
            step(f"Saving slide {number} of {len(moments)}")
            name = f"slide-{number:02d}.png"
            grab(video, moment, out / name, crop)
            result["outputs"].append({"file": name, "type": "image", "label": f"Slide {number}", "at": moment})
        count = len(moments)
        result["message"] = f"Found slides. Saved {count} slide{'' if count == 1 else 's'} as PNG."
    else:
        step("Cropping the video")
        run(["ffmpeg", "-v", "error", "-y", "-t", f"{seconds:.3f}", "-i", str(video), "-vf", crop,
             "-c:v", "libx264", "-crf", "20", "-preset", "medium", "-pix_fmt", "yuv420p",
             *(["-c:a", "aac", "-b:a", "160k"] if info["audio"] else ["-an"]),
             "-movflags", "+faststart", str(out / "screenshare.mp4")])
        result["outputs"].append({"file": "screenshare.mp4", "type": "video", "label": "Cropped video"})
        result["message"] = "Found a shared screen and cropped the clip to it."
    return result


def process(path: Path, out: Path, mode: str = "auto", step=lambda text: None) -> dict:
    """Crop one file. `mode` is auto, slide or screenshare (it only matters for clips). Returns the result."""
    from PIL import Image, UnidentifiedImageError

    out.mkdir(parents=True, exist_ok=True)
    result = {"found": False, "notes": [], "outputs": []}
    step("Loading Florence-2 (the first time, this downloads about 1.6 GB)")
    load()
    try:
        image = Image.open(path)
        image.load()
    except (UnidentifiedImageError, OSError):
        return process_video(path, out, mode, result, step)
    return process_image(image.convert("RGB"), out, result, step)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Crop a picture or short clip to its slide or shared screen.")
    parser.add_argument("file", type=Path)
    parser.add_argument("--mode", choices=["auto", "slide", "screenshare"], default="auto")
    parser.add_argument("--out", type=Path, help="folder for the results (default: outputs/<file name>)")
    args = parser.parse_args()
    folder = args.out or Path(__file__).parent / "outputs" / args.file.stem
    print(json.dumps(process(args.file.expanduser(), folder, args.mode, step=print), indent=2))
    print(f"Results are in {folder}")

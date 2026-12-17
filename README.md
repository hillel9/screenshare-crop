# Crop to the slide or shared screen

Drop a picture or a short clip of a meeting recording. The app finds the slide or shared screen with
[Florence-2](https://huggingface.co/florence-community/Florence-2-large) and cuts away everything around it
(camera tiles, black bars, the meeting app's own frame).

- A picture becomes a cropped PNG.
- A clip of slides becomes one PNG for each different slide.
- A clip of a shared screen becomes a cropped MP4, with its sound.
- If there is no slide or shared screen, the app says so and writes nothing.

Everything runs on your own computer. The files you drop are not sent anywhere.

## What you need

- Python 3.10 or newer
- [ffmpeg](https://ffmpeg.org) (on a Mac: `brew install ffmpeg`)
- About 5 GB of free disk space. The first run downloads PyTorch and the Florence-2 model (about 1.6 GB).

It was built and tested on an Apple Silicon Mac. It should also use an NVIDIA GPU if there is one, and falls back
to the CPU, which is slower. That has not been tested.

## Run it

```bash
./run.sh
```

Then open http://localhost:8770. The first start takes a few minutes because it installs the Python packages,
and the first file takes longer because the model is downloaded.

On Windows, or to do the steps by hand:

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt    # Windows: .venv\Scripts\python
.venv/bin/python app.py
```

## Try it

Two sample clips are in `samples/`, and the page has a button for each:

- `slide.mp4`: a meeting where slides are presented. The result is two PNG slides.
- `screen-share.mp4`: a meeting where a browser is shared. The result is a cropped video.

You can also run it without the page:

```bash
.venv/bin/python cropper.py samples/slide.mp4
```

The results go to `outputs/`.

## How it works

1. For a clip, ffmpeg takes 8 frames spread over the clip.
2. Florence-2 is asked to locate "a slide or a shared screen" on each frame and returns a box.
3. The most common box is used. Each side is then moved to the nearest strong straight edge in the pixels,
   because the model's boxes are a few pixels off.
4. The cropped area is checked with Florence-2 again: it must contain text and must not be mostly people.
   Florence-2 always returns some box, so this check is what makes "nothing found" possible.
5. For a clip, the app watches how the cropped area changes. If it stays still and then changes all at once, it
   is slides, and one PNG is saved per slide. If it keeps changing a little (a cursor, menus, scrolling), it is a
   shared screen, and ffmpeg crops the video.

The settings are at the top of `cropper.py`.

## Limits

- Only the first 60 seconds of a clip are used.
- One crop is used for the whole clip. If the layout changes halfway, the crop follows the most common layout,
  and the page tells you.
- Choosing between slides and shared screen is a guess from how much the picture moves. Slides with animations
  can be taken for a shared screen. Use the "A clip becomes" choice on the page to decide yourself.
- A slide or screen with almost no text, or one that is mostly a photo of people, is reported as not found.
- HEIC pictures are not supported.

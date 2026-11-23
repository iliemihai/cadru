# Cadru

Turn a video into a presentation outline: chapters, key points, and the frame worth putting on each slide.

Everything heavy runs on your own Mac. The video never leaves it. A small local server calls the
on-device speech and text-recognition engines; the page does the rest in the browser.

![one screenshot would go here](docs/screenshot.png)

## What it does

1. **Reads the MP4 structure** straight from the container — bytes per frame tell you where the cuts are,
   without decoding the video. 34 minutes of 1080p: under a second, 586 cuts.
2. **Collapses cuts into distinct shots** by comparing 128×72 grayscale thumbnails.
3. **Transcribes** with the macOS 26 speech engine (`SpeechAnalyzer`), on the Neural Engine: ~50× realtime.
   Falls back to Whisper in the browser (WebGPU) when the server isn't running or the language isn't supported.
4. **Reads the text on screen** with Vision, on every shot. Chapter cards ("Chapter 2: The Climb") become
   the chapters; the text becomes evidence for later.
5. **Builds the outline.** Either locally (topic shifts via embeddings) or, with an API key, by asking
   Claude to rebuild how the video is organised: chapters → key points → one frame per point.
6. **Verifies the chosen frames** by sending them back at 768px: burned-in subtitles, unfinished animations
   and talking heads get replaced.
7. **Writes the slides**: title, 2–3 bullets and a speaker note per slide, strictly from the evidence
   collected under that slide.

You then adjust everything with the mouse: drag chapter edges, drag frames to move them, `F` to add a frame
at the playhead, `C` to cut a new chapter, `⌫` to remove one.

## Install

Needs macOS 26 (for the speech engine), Xcode command line tools (`swiftc`), `ffmpeg` and `yt-dlp`.

```bash
brew install ffmpeg yt-dlp
```

Optional, for the Claude passes:

```bash
pip install anthropic
```

```bash
echo "sk-ant-..." > ~/Downloads/cadru_key.txt && chmod 600 ~/Downloads/cadru_key.txt
```

The key file can also live at `~/.config/cadru/api_key`. It is read only by the local server and never
leaves your machine except as the `Authorization` header of the API call.

## Run

```bash
python3 cadru_server.py
```

It opens `http://127.0.0.1:8765`. Drop a video on the page, or paste a YouTube link (yt-dlp fetches it).
At startup the terminal says whether Claude is configured; the page header shows what is active.

Without the server you can still open `cadru.html` directly, but then there is no text recognition,
no fast transcription and no Claude — only the local fallback.

## Output

- **Copy skeleton** — one Markdown file: rules against invention, one slot per slide, and under each slot
  the evidence it must be written from (what is said, what is on screen, which frame).
- **Download package (.zip)** — the filled skeleton, `structura.json`, an SRT transcript and the frames.

`structura.json` already holds the whole deck: chapters, points, slide title, bullets, speaker note, and
the frame for each. Rendering it to HTML, PPTX or anything else is a template away.

## Measured

On an M-series Mac, a 34-minute 1080p video:

| Step | Time |
|---|---|
| Parse + find 586 cuts | 1 s |
| Scan cuts → 518 distinct shots | 17 s |
| Text on screen (Vision) | 12 s |
| Transcription (Apple, Neural Engine) | 41 s |
| Chapters, frames, titles | 15 s |
| **Local total** | **~1 min 15 s** |
| Claude: structure + frame verification + slides | ~110 s, ~0.3 $ |

## Evaluation

`cadru_eval.py` scores a run against the chapters the author put on YouTube — an objective reference
nobody on this side wrote:

```bash
python3 cadru_eval.py score structura.json --url "https://www.youtube.com/watch?v=..."
```

It reports boundary precision/recall/F1 at ±10 s and ±30 s, mean boundary error, how much of the video is
covered by slides, gaps longer than two minutes, and what share of the numbers printed on slides actually
appear in that slide's own source.

## Design notes

Three ideas carry most of the weight.

**The codec already knows where things happen.** Bytes per frame spike on cuts and motion and drop when the
picture settles. Reading that is free — no decoding, no model.

**A transition is a blend of two images, so it always loses detail.** "Has the picture settled?" measured as
"did it stop changing?" fails on slow fades, which change very little per frame. Measuring detail instead
(hard edges over flat areas) catches every kind of transition. Where moments exist that genuinely stand
still, the most detailed of those wins.

**Invariants beat eyeballing.** After each build, `check()` asserts what must be true of any video: chapters
in order and covering the whole duration, no frame inside a skipped range or outside the video, no
duplicates, each chapter card attached to the chapter it announces, nothing lost on the way to the outline.
A second pass verifies that no chosen frame was caught mid-transition. Violations go to the log, so the
class of bug is caught rather than the instance.

## Files

| File | What it is |
|---|---|
| `cadru.html` | The whole app: MP4 parsing, shot detection, UI, exports |
| `cadru_server.py` | Local server: static page, yt-dlp, OCR, transcription, Claude |
| `cadru_ocr.swift` | Text recognition via Vision (compiled on first run) |
| `cadru_asr.swift` | Transcription via SpeechAnalyzer (compiled on first run) |
| `cadru_eval.py` | Benchmark against official YouTube chapters |

## Limits

- The speech engine covers the languages macOS ships; Romanian is not among them, so Romanian video falls
  back to Whisper in the browser (~20× slower).
- Frames are uncropped video stills. A blackboard filmed from across the room stays a blackboard filmed
  from across the room.
- Handwriting and formulas defeat the text recognition; there the transcript carries everything.
- WebNN does not exist in Chrome, so a page cannot reach the Neural Engine on its own. That is why there
  is a server.

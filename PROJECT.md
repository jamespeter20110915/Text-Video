# Text and ASCII Video Renderer

## Purpose

This project converts ordinary video frames into either configurable grayscale text blocks or fixed, edge-aware monochrome ASCII art. The text-block mode retains direct control over each luminance level; ASCII mode intentionally exposes only horizontal character resolution.

## Current stage

The renderer is a functional single-process Python CLI. It supports validated configuration, interactive palette editing, frame-streamed MP4 generation, and focused automated tests. There is no packaged desktop UI or deployment workflow.

## Major capabilities

- Generate any evenly spaced black-to-white palette from 2 through 256 levels.
- Assign an independent UTF-8 text string, including an intentional empty string, to every level.
- Reconfigure the palette interactively without editing Python.
- Validate and display a palette without opening an input video.
- Stream frames directly through OpenCV and Pillow without shared frame directories.
- Publish output only after successful encoding and refuse accidental overwrite by default.
- Render fixed white ASCII on black using punctuation/alphanumeric luminance glyphs, Sobel contour direction, and automatic `+ * #` corner/intersection topology.
- Select ASCII detail from 40 through 240 horizontal columns without consulting the user text mapping.

## Non-goals

- Arbitrary color palettes or user-selectable ASCII glyph/color ramps.
- Subject segmentation or hybrid solid-color/ASCII compositing.
- Audio copying or remuxing.
- Automatic text wrapping or font shrinking for long strings. Overflow is clipped to its own block.
- A GUI, web service, or distributed render pipeline.

## Technology stack

- Python 3.11+
- OpenCV for video decoding/encoding and BGR/gray conversion
- NumPy for deterministic luminance quantization
- Pillow for block and text rendering
- Standard-library `argparse`, `json`, `tempfile`, and `unittest`

## Directory structure

- `main.py`: CLI, configuration model, palette generation, quantization, rendering, and video processing.
- `config.json`: default video/render settings and the current color-to-text mapping.
- `tests/test_main.py`: pure-function, CLI, rendering, and synthetic-video tests.
- `README.md`: Chinese user instructions.
- `CURRENT_TASK.md`: authoritative implementation and validation handoff.
- `AGENTS.md`: repository operating rules.

## Execution flow

1. Load and fully validate `config.json`.
2. Derive the level count from the ordered `levels` array and verify every color against the uniform grayscale formula.
3. Open the input video, validate FPS and the first frame, and choose the active mode's bounded character grid.
4. In text-block mode, map resized luminance with `(gray * level_count) // 256` and render the configured block/text pair.
5. In ASCII mode, fit the source into a centered aspect-preserving viewport, resize to a tall-glyph-compensated grid, calculate Sobel gradients, map strong edge tangents to `- | / \`, use 3x3 direction votes plus deterministic local suppression to map sparse multi-direction detail to `+ * #`, and map remaining cells through a fixed punctuation/alphanumeric brightness ramp.
6. Clip/cache block images or glyph masks within individual cells.
7. Encode to a unique temporary MP4 in the destination directory, then atomically replace the requested output only when the run succeeds.

## Configuration

`config.json` is UTF-8. The ordered `levels` array is the palette contract: index 0 is black, the final index is white, and array length is the number of levels. Users should change text directly or use `main.py --configure --levels N`; colors are generated values, not free-form input.

Both output dimensions must be even because the fixed `mp4v` writer can silently crop odd dimensions.

Paths declared in the configuration are relative to the configuration file. CLI overrides are relative to the invoking process. An explicit `font_path` is also relative to the configuration file.

ASCII mode is selected per run with `--ascii COLUMNS`. Its hard range is 40-240 columns. After aspect-preserving fitting, both dimensions of every character cell in the source viewport must provide at least four output pixels; narrow or portrait sources can therefore require fewer columns even on a large canvas. Output pixel dimensions remain the shared configuration values. Its brightness, directional, and junction glyphs are fixed implementation details and cannot be supplied through configuration or CLI arguments.

## Development and testing

Install from `requirements.txt` in an isolated environment. Run:

```powershell
python -B -m unittest discover -s tests -v
python -B main.py --show-palette
```

The integration test creates its source and output videos under a system temporary directory and removes them after verification. No production video is required for configuration or unit tests.

## Known limitations and risks

- OpenCV encoding does not preserve the source audio stream.
- The `mp4v` writer depends on the codecs included in the installed OpenCV build.
- Long strings are clipped rather than resized, so part of the text can be hidden in a small block.
- Font discovery is platform-dependent. Text-block mode honors an explicit `font_path`; ASCII intentionally ignores it and uses an automatic monospaced fallback.
- Very long or high-resolution output remains CPU-bound because Pillow draws every block for every frame.
- ASCII output is full-frame monochrome; it does not preserve a selected subject as solid source color.
- This directory was not a Git repository at the start of the configurable-palette task.

## Long-term direction

Potential later work includes audio remuxing through FFmpeg, a live palette preview, automatic text fitting, codec selection, and a desktop UI. These are not part of the current task.

## Documentation index

- User guide: `README.md`
- Agent rules: `AGENTS.md`
- Active handoff: `CURRENT_TASK.md`

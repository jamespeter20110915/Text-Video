# Repository instructions

Read `PROJECT.md`, `CURRENT_TASK.md`, and `README.md` before changing code.

## Stack and commands

- Language: Python 3.11+
- Dependencies: `requirements.txt`
- Install: `py -3.11 -m venv .venv`, then `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`
- Tests: `.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v`
- Palette validation: `.\.venv\Scripts\python.exe -B main.py --show-palette`
- ASCII render: `.\.venv\Scripts\python.exe main.py --ascii 120 --output ascii_output.mp4`

## Code responsibilities

- `main.py` owns configuration validation, grayscale quantization, Sobel contour mapping, both render modes, and video streaming.
- `config.json` is the user-editable default configuration. Users may edit `levels[*].text`; grayscale colors must remain generated and evenly spaced.
- `tests/test_main.py` must keep all video fixtures inside `tempfile.TemporaryDirectory()`.

## Safety and compatibility

- Do not delete or overwrite user videos. Normal rendering must require `--overwrite` when the destination already exists.
- Do not recreate the legacy fixed `temp_frames` or `temp_processed` workflow.
- Importing `main` must have no filesystem or video-processing side effects.
- ASCII mode must remain fixed-glyph, monochrome, and independent of `levels[*].text`; only 40-240 horizontal character columns are user-adjustable. Keep punctuation/alphanumeric brightness glyphs and automatic line/junction topology internal rather than adding glyph-selection options.
- Keep relative paths in `config.json` relative to that file, while CLI path overrides remain relative to the caller's working directory.
- Preserve UTF-8 Chinese text with `ensure_ascii=False` when writing JSON.
- The current output is intentionally silent; audio preservation is outside the current scope and must not be claimed.
- Do not commit or push unless the user explicitly asks.

After functional changes, update `README.md`, `PROJECT.md`, and `CURRENT_TASK.md`, run the focused tests, and record exact results.

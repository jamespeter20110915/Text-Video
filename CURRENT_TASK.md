# Rich automatic ASCII glyph classification

## Status

Completed

## Last update

2026-07-28 10:46:52 +08:00

## User goal

Keep ASCII mode automatic and resolution-only, but make its output use more than horizontal and vertical line glyphs. The fixed renderer should describe straight edges, diagonal edges, corners/intersections, textures, and brightness regions with a visibly richer internal character set.

## Scope delivered

- Preserved `--ascii COLUMNS` as the only ASCII-specific user control (`40-240`).
- Kept every ASCII glyph, threshold, font choice, and classification rule internal and non-configurable.
- Replaced the short line-heavy brightness ramp with the fixed 16-level ` .,:;i1tfLCG08B@` ramp, which contains punctuation, letters, and digits while reserving structural symbols for contours.
- Retained `-`, `|`, `/`, and `\` for coherent horizontal, vertical, and diagonal contours.
- Added automatic `+`, `*`, and `#` output for local two-, three-, and four-direction topology such as corners, intersections, and complex texture.
- Added edge-position gating and deterministic 5x5 local suppression so complex glyphs remain sparse and do not form blocks over uniform regions.
- Preserved monochrome output, aspect correction, safe temporary publication, existing-output protection, and the independent grayscale text-block mode.
- Added focused classification coverage, updated user/project/agent documentation, and visually verified the supplied reference image.

## Explicit non-scope

- User-selectable ASCII characters, text mappings, fonts, colors, thresholds, or styles.
- Subject segmentation, source-color compositing, audio remuxing, GUI work, dependency upgrades, Git initialization, commit, or push.

## Repository state at task start

- Working directory: `D:\Coding\文字视频`.
- Git inspection: unavailable because this directory is not a Git repository.
- Existing ASCII implementation: completed fixed-glyph Sobel renderer with a short ` .:-=+*#%@` brightness ramp and four contour directions.
- Existing test baseline: 41/41 tests passed in 0.402 seconds with the local Python 3.11/OpenCV environment.
- Existing user-owned `config.json` and grayscale mappings were preserved and not modified.

## Implementation details

1. Brightness mapping still uses deterministic equal-width buckets, but the internal ramp now covers punctuation, letters, and digits and deliberately excludes `- | / \ + * #`.
2. The existing strong-edge rule remains `max(64, P70(nonzero Sobel magnitude))` so ordinary coherent contours retain their orientation glyph.
3. A supporting weak-edge threshold uses `max(32, 0.5 * strong_threshold)` to retain nearby directional evidence without promoting isolated noise by itself.
4. Sobel tangents are quantized into four unsigned direction bins. `_box_sum_3x3()` counts local evidence for each bin.
5. `_classify_ascii_junctions()` requires at least four nearby weak edges and one strong-edge anchor. Two, three, or four locally meaningful direction bins map to `+`, `*`, or `#`; topology output overrides both brightness and ordinary line glyphs.
6. Two-direction markers must sit on a supporting weak edge; symmetric three-/four-direction centers may remain valid without a center gradient. `_suppress_ascii_junction_clusters()` keeps only the unique highest-priority marker in each 5x5 neighborhood, preferring more directions, a strong/weak center, and higher votes in that order.
7. One-direction neighborhoods remain ordinary line contours, while weak-only noise cannot create junction glyphs.

## Completed work by file

- `main.py`: added the richer fixed brightness ramp, explicit contour/complex glyph constants, weak-edge support, 3x3 direction voting, topology priority, and deterministic 5x5 junction-cluster suppression.
- `tests/test_main.py`: expanded from 41 to 48 tests with ramp-category/bucket contracts, exact two-/three-/four-direction topology, noise suppression, end-to-end corner placement, generic cluster suppression, and a thin-cross single-marker regression; existing directional/video/safety tests remain intact.
- `README.md`: documented the three automatic glyph categories, resolution-only boundary, and viewport-aware four-pixel cell requirement for narrow/portrait sources.
- `PROJECT.md`: synchronized architecture, configuration constraints, execution flow, and ASCII font behavior.
- `AGENTS.md`: recorded the stable rule that richer brightness/topology glyphs remain internal rather than becoming user options.
- `CURRENT_TASK.md`: recorded scope, design, validation, limitations, and the exact continuation point.

No files were deleted. `config.json`, `.gitignore`, and `requirements.txt` were not changed.

## Commands and validation

- Re-read all repository instructions and relevant implementation, tests, configuration, dependency, ignore, and user/project documentation.
- Repeated Git checks confirmed that the directory is not a Git repository, so branch, staged-state, history, and Git diff inspection are unavailable.
- Baseline: `C:\Users\58409\AppData\Local\Programs\Python\Python311\python.exe -B -m unittest discover -s tests -v` passed 41/41 tests in 0.402 seconds.
- One attempted focused module command failed before collecting tests with `ModuleNotFoundError: No module named 'tests.test_main'` because `tests` is not a Python package. No project change was needed; validation continued through the repository's documented discovery command.
- The first richer-glyph suite passed 46/46 tests, but independent review found that overlapping topology windows could still form `+ * #` clusters. This was treated as a P2 visual issue rather than hidden by the passing suite.
- Added edge-position gating, priority-based 5x5 local suppression, and two regression tests. Synthetic probes then produced exactly one `+` at an L/quadrant corner and exactly one center `#` for a thin cross, with no surrounding `+` cluster.
- Final full suite: the same discovery command passed 48/48 tests in 0.359 seconds, with 0 failures, 0 errors, and 0 skips.
- `python -B main.py --help`: passed and showed only `--ascii COLUMNS` for ASCII control, with the documented `40-240` range and recommended `120` value.
- Rendered the supplied screenshot at 120 columns through the final code and inspected the full-resolution result. The selected grid contained spaces; punctuation; letters; digits; `- | / \`; and `+ * #`. After cluster suppression, complex-glyph counts were `+ = 22`, `* = 34`, and `# = 6`, leaving the surrounding brightness and directional detail intact.
- Preview: `C:\Users\58409\.codex\visualizations\2026\07\28\019fa65f-de3c-7130-8464-80ed74a6beba\ascii-rich-preview.png`.
- Independent design review supported the fixed 16-level ramp plus strong/weak local direction voting. Independent documentation review found and corrected wording about the explicit 120 value and viewport-aware resolution limits. Independent final code review found the initial cluster issue, then confirmed the gating/NMS fix and new regression coverage resolved it with no remaining blocker or P2.

## Build result

Not applicable: this is an interpreted Python CLI. Import, CLI parsing, pure classification, frame rendering, and both synthetic-video paths passed.

## Known warnings and limitations

- No real user video was supplied, so production-length motion, performance, and temporal stability were not observed. The existing isolated three-frame ASCII video path passed.
- The adaptive edge threshold is evaluated per frame and can still show slight contour flicker on unusually noisy footage; temporal smoothing remains a possible later enhancement.
- Multi-direction glyphs intentionally appear around corners, curves, crossings, and dense detail. The supplied reference preview was visually inspected and showed a balanced mixture, but a specific real video may justify later fixed-threshold tuning.
- ASCII output remains full-frame black/white and does not preserve a solid-color subject like the reference screenshot.
- Output remains silent because the existing OpenCV pipeline does not remux source audio.
- Narrow or portrait sources may not support the full 240 columns because both dimensions of each cell inside the aspect-preserved viewport must remain at least four pixels.
- The generic Python command in the Codex sandbox cannot execute this environment; validation used the known local Python 3.11 installation with the required packages.

## Blockers and unresolved issues

None for the clarified request.

## Exact next action

Render a real video with the recommended starting value:

```powershell
python main.py --ascii 120 --input .\素材.mp4 --output .\ascii_output.mp4
```

Use `40-80` for a coarser result or `160-240` for more detail when the aspect-preserved output area can fit it. Add `--overwrite` only when intentionally replacing an existing destination.

## Completion criteria

- Automatic punctuation, letter, and digit brightness glyphs: met.
- Correct horizontal, vertical, and both diagonal contour glyphs: met.
- Automatic corner/intersection/complex-detail glyphs: met.
- No ASCII character/text/color controls beyond 40-240 columns: met.
- Existing text-block and safe video behavior preserved: met.
- Automated and supplied-image visual verification: met.

## Chinese user summary

ASCII 已升级为固定的丰富自动分类：普通明暗区域会出现标点、字母和数字，直线轮廓使用四方向线条，转角、交叉与复杂纹理会稀疏地自动使用 `+`、`*`、`#`，不会在局部堆成字符块。界面仍然只允许调整 `40-240` 列分辨率，不增加文字或字符选择项；48 项测试及参考图预览均已通过。

"""Render video as configurable text blocks or edge-aware ASCII art."""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont


CONFIG_VERSION = 1
MIN_LEVELS = 2
MAX_LEVELS = 256
DEFAULT_CONFIG_PATH = Path(__file__).with_name("config.json")
DEFAULT_LEVEL_TEXTS = ["面", "气", "河", "北", "富", "兰", "克", "林", "包", "渣"]
HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
ASCII_BRIGHTNESS_RAMP = " .,:;i1tfLCG08B@"
ASCII_CONTOUR_GLYPHS = ("-", "\\", "|", "/")
ASCII_COMPLEX_GLYPHS = "+*#"
MIN_ASCII_COLUMNS = 40
MAX_ASCII_COLUMNS = 240
DEFAULT_ASCII_COLUMNS = 120
ASCII_CELL_ASPECT = 0.5
ASCII_EDGE_MIN_MAGNITUDE = 64.0
ASCII_WEAK_EDGE_MIN_MAGNITUDE = 32.0
ASCII_WEAK_EDGE_RATIO = 0.5
ASCII_JUNCTION_SUPPRESSION_RADIUS = 2
MIN_ASCII_CELL_PIXELS = 4

PrintFunction = Callable[[str], None]


class ConfigurationError(ValueError):
    """Raised when the renderer configuration is invalid."""


@dataclass(frozen=True)
class PaletteLevel:
    """One generated grayscale color and its user-editable text."""

    value: int
    color: str
    text: str


@dataclass(frozen=True)
class RenderConfig:
    """Validated renderer configuration."""

    input_video_path: str
    output_video_path: str
    output_width: int
    output_height: int
    target_columns: int
    font_path: str | None
    font_size: int
    levels: tuple[PaletteLevel, ...]


def _validate_level_count(level_count: int) -> None:
    if isinstance(level_count, bool) or not isinstance(level_count, int):
        raise ConfigurationError("灰度级数必须是整数。")
    if not MIN_LEVELS <= level_count <= MAX_LEVELS:
        raise ConfigurationError(
            f"灰度级数必须在 {MIN_LEVELS} 到 {MAX_LEVELS} 之间。"
        )


def grayscale_value(level_index: int, level_count: int) -> int:
    """Return an evenly spaced 0..255 value using integer half-up rounding."""

    _validate_level_count(level_count)
    if not 0 <= level_index < level_count:
        raise IndexError("灰度级别索引越界。")
    denominator = level_count - 1
    return (level_index * 255 + denominator // 2) // denominator


def gray_hex(value: int) -> str:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 255:
        raise ValueError("灰度值必须是 0 到 255 的整数。")
    return f"#{value:02X}{value:02X}{value:02X}"


def generate_palette_entries(
    level_count: int, texts: Sequence[str] | None = None
) -> list[dict[str, str]]:
    """Generate black-to-white palette entries for JSON configuration."""

    _validate_level_count(level_count)
    if texts is None:
        normalized_texts = [""] * level_count
    else:
        normalized_texts = list(texts)
        if len(normalized_texts) != level_count:
            raise ConfigurationError(
                f"文字数量必须等于灰度级数：需要 {level_count} 项，实际为 "
                f"{len(normalized_texts)} 项。"
            )
        if any(not isinstance(text, str) for text in normalized_texts):
            raise ConfigurationError("每一级的 text 都必须是字符串。")

    return [
        {
            "color": gray_hex(grayscale_value(index, level_count)),
            "text": normalized_texts[index],
        }
        for index in range(level_count)
    ]


DEFAULT_CONFIG_DATA: dict[str, Any] = {
    "version": CONFIG_VERSION,
    "input_video_path": "input_video.mp4",
    "output_video_path": "output_video.mp4",
    "output_width": 1920,
    "output_height": 1080,
    "target_columns": 60,
    "font_path": None,
    "font_size": 20,
    "levels": generate_palette_entries(10, DEFAULT_LEVEL_TEXTS),
}


def _require_positive_integer(data: dict[str, Any], key: str) -> int:
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigurationError(f"{key} 必须是正整数。")
    return value


def _parse_gray_color(color: Any, index: int) -> int:
    if not isinstance(color, str) or not HEX_COLOR_RE.fullmatch(color):
        raise ConfigurationError(
            f"levels[{index}].color 必须使用 #RRGGBB 格式。"
        )
    red = int(color[1:3], 16)
    green = int(color[3:5], 16)
    blue = int(color[5:7], 16)
    if red != green or green != blue:
        raise ConfigurationError(f"levels[{index}].color 必须是灰色。")
    return red


def validate_config_data(data: Any) -> RenderConfig:
    """Validate decoded JSON and return an immutable configuration."""

    if not isinstance(data, dict):
        raise ConfigurationError("配置文件顶层必须是 JSON 对象。")

    required_keys = set(DEFAULT_CONFIG_DATA)
    missing_keys = sorted(required_keys - set(data))
    unknown_keys = sorted(set(data) - required_keys)
    if missing_keys:
        raise ConfigurationError(f"配置缺少字段：{', '.join(missing_keys)}。")
    if unknown_keys:
        raise ConfigurationError(f"配置包含未知字段：{', '.join(unknown_keys)}。")

    if isinstance(data["version"], bool) or data["version"] != CONFIG_VERSION:
        raise ConfigurationError(
            f"仅支持配置版本 {CONFIG_VERSION}，实际为 {data['version']!r}。"
        )

    for path_key in ("input_video_path", "output_video_path"):
        path_value = data[path_key]
        if not isinstance(path_value, str) or not path_value.strip():
            raise ConfigurationError(f"{path_key} 必须是非空字符串。")

    output_width = _require_positive_integer(data, "output_width")
    output_height = _require_positive_integer(data, "output_height")
    target_columns = _require_positive_integer(data, "target_columns")
    font_size = _require_positive_integer(data, "font_size")
    if output_width % 2 != 0 or output_height % 2 != 0:
        raise ConfigurationError(
            "output_width 和 output_height 必须是偶数，以避免 mp4v 编码器静默裁切画面。"
        )
    if target_columns > output_width:
        raise ConfigurationError("target_columns 不能大于 output_width。")

    font_path = data["font_path"]
    if font_path is not None and (
        not isinstance(font_path, str) or not font_path.strip()
    ):
        raise ConfigurationError("font_path 必须是非空字符串或 null。")

    raw_levels = data["levels"]
    if not isinstance(raw_levels, list):
        raise ConfigurationError("levels 必须是数组。")
    level_count = len(raw_levels)
    _validate_level_count(level_count)

    levels: list[PaletteLevel] = []
    for index, raw_level in enumerate(raw_levels):
        if not isinstance(raw_level, dict):
            raise ConfigurationError(f"levels[{index}] 必须是 JSON 对象。")
        if set(raw_level) != {"color", "text"}:
            raise ConfigurationError(
                f"levels[{index}] 必须且只能包含 color 和 text。"
            )

        parsed_value = _parse_gray_color(raw_level["color"], index)
        expected_value = grayscale_value(index, level_count)
        expected_color = gray_hex(expected_value)
        if parsed_value != expected_value:
            raise ConfigurationError(
                f"levels[{index}].color 应为等间距灰阶 {expected_color}；"
                "请用 --configure 重新生成颜色。"
            )

        text = raw_level["text"]
        if not isinstance(text, str):
            raise ConfigurationError(f"levels[{index}].text 必须是字符串。")
        if any(ord(character) < 32 or ord(character) == 127 for character in text):
            raise ConfigurationError(
                f"levels[{index}].text 不能包含换行、制表符或控制字符。"
            )
        levels.append(PaletteLevel(expected_value, expected_color, text))

    return RenderConfig(
        input_video_path=data["input_video_path"],
        output_video_path=data["output_video_path"],
        output_width=output_width,
        output_height=output_height,
        target_columns=target_columns,
        font_path=font_path,
        font_size=font_size,
        levels=tuple(levels),
    )


def config_to_data(config: RenderConfig) -> dict[str, Any]:
    """Convert a validated configuration back to canonical JSON data."""

    return {
        "version": CONFIG_VERSION,
        "input_video_path": config.input_video_path,
        "output_video_path": config.output_video_path,
        "output_width": config.output_width,
        "output_height": config.output_height,
        "target_columns": config.target_columns,
        "font_path": config.font_path,
        "font_size": config.font_size,
        "levels": [
            {"color": level.color, "text": level.text} for level in config.levels
        ],
    }


def load_config(config_path: Path) -> RenderConfig:
    try:
        with config_path.open("r", encoding="utf-8") as config_file:
            data = json.load(config_file)
    except FileNotFoundError as error:
        raise ConfigurationError(
            f"找不到配置文件：{config_path}。可先运行 --configure 创建。"
        ) from error
    except json.JSONDecodeError as error:
        raise ConfigurationError(
            f"配置文件不是有效 JSON：第 {error.lineno} 行第 {error.colno} 列。"
        ) from error
    return validate_config_data(data)


def save_config(config_path: Path, data: dict[str, Any]) -> RenderConfig:
    """Validate and atomically save UTF-8 configuration data."""

    config = validate_config_data(data)
    canonical_data = config_to_data(config)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=f".{config_path.name}.",
            suffix=".tmp",
            dir=config_path.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(canonical_data, temporary_file, ensure_ascii=False, indent=2)
            temporary_file.write("\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, config_path)
        temporary_path = None
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return config


def resize_text_mapping(texts: Sequence[str], new_level_count: int) -> list[str]:
    """Resample an existing text mapping across a new grayscale level count."""

    _validate_level_count(new_level_count)
    current_texts = list(texts)
    if any(not isinstance(text, str) for text in current_texts):
        raise ConfigurationError("现有 text 映射包含非字符串值。")
    if not current_texts:
        return [""] * new_level_count
    if len(current_texts) == new_level_count:
        return current_texts
    if len(current_texts) == 1:
        return current_texts * new_level_count

    denominator = new_level_count - 1
    return [
        current_texts[
            (index * (len(current_texts) - 1) + denominator // 2) // denominator
        ]
        for index in range(new_level_count)
    ]


def _load_editable_data(
    config_path: Path, allow_broken_levels: bool = False
) -> tuple[dict[str, Any], list[str]]:
    if not config_path.exists():
        data = copy.deepcopy(DEFAULT_CONFIG_DATA)
        return data, list(DEFAULT_LEVEL_TEXTS)

    try:
        with config_path.open("r", encoding="utf-8") as config_file:
            raw_data = json.load(config_file)
    except json.JSONDecodeError as error:
        raise ConfigurationError(
            f"配置文件不是有效 JSON：第 {error.lineno} 行第 {error.colno} 列。"
        ) from error
    if not isinstance(raw_data, dict):
        raise ConfigurationError("配置文件顶层必须是 JSON 对象。")

    data = copy.deepcopy(DEFAULT_CONFIG_DATA)
    data.update(raw_data)
    raw_levels = data.get("levels")
    if not isinstance(raw_levels, list) or not raw_levels:
        if allow_broken_levels:
            return data, []
        raise ConfigurationError("levels 必须是非空数组，才能进入编辑模式。")

    texts: list[str] = []
    for index, raw_level in enumerate(raw_levels):
        if not isinstance(raw_level, dict) or not isinstance(raw_level.get("text"), str):
            if allow_broken_levels:
                texts.append("")
                continue
            raise ConfigurationError(f"levels[{index}].text 必须是字符串。")
        text = raw_level["text"]
        if any(ord(character) < 32 or ord(character) == 127 for character in text):
            if allow_broken_levels:
                texts.append("")
                continue
            raise ConfigurationError(
                f"levels[{index}].text 不能包含换行、制表符或控制字符。"
            )
        texts.append(text)
    return data, texts


def configure_interactively(
    config_path: Path,
    requested_level_count: int | None = None,
    input_function: Callable[[str], str] = input,
    print_function: PrintFunction = print,
) -> RenderConfig | None:
    """Edit the grayscale count and every associated text value in the terminal."""

    data, existing_texts = _load_editable_data(
        config_path, allow_broken_levels=requested_level_count is not None
    )
    current_level_count = len(existing_texts)

    if requested_level_count is None:
        while True:
            raw_count = input_function(
                f"黑白颜色数量（{MIN_LEVELS}-{MAX_LEVELS}，当前 {current_level_count}）："
            ).strip()
            if not raw_count:
                level_count = current_level_count
                break
            try:
                level_count = int(raw_count)
                _validate_level_count(level_count)
                break
            except (ValueError, ConfigurationError) as error:
                print_function(f"输入无效：{error}")
    else:
        _validate_level_count(requested_level_count)
        level_count = requested_level_count

    metadata_probe = copy.deepcopy(data)
    metadata_probe["levels"] = generate_palette_entries(level_count)
    validate_config_data(metadata_probe)

    texts = resize_text_mapping(existing_texts, level_count)
    entries = generate_palette_entries(level_count, texts)

    if 0 < level_count < current_level_count:
        print_function(
            f"注意：颜色数量将从 {current_level_count} 减少到 {level_count}，"
            "未被采样的旧文字映射会在确认保存后舍弃。"
        )
    print_function("以下按最黑 → 最白的顺序逐个编辑文字。")
    print_function("直接回车保留当前值；输入 /blank 可清空该颜色的文字。")

    while True:
        for index, entry in enumerate(entries):
            current_text = entry["text"]
            if index == 0:
                shade_description = "最黑"
            elif index == level_count - 1:
                shade_description = "最白"
            else:
                shade_description = "黑→白"
            prompt = (
                f"第 {index + 1}/{level_count} 个（{shade_description}，"
                f"{entry['color']}）文字 "
                f"{json.dumps(current_text, ensure_ascii=False)}："
            )
            new_text = input_function(prompt)
            if new_text == "":
                continue
            if new_text.strip().lower() == "/blank":
                entry["text"] = ""
            else:
                entry["text"] = new_text

        preview_data = copy.deepcopy(data)
        preview_data["levels"] = entries
        preview_config = validate_config_data(preview_data)
        print_function("最终颜色与文字预览：")
        print_palette(preview_config, print_function)
        decision = input_function(
            "确认保存？输入 y 保存，输入 r 返回重填，直接回车或其他内容取消 [y/r/N]："
        ).strip().lower()
        if decision in {"y", "yes"}:
            config = save_config(config_path, preview_data)
            print_function(f"配置已保存：{config_path}")
            return config
        if decision in {"r", "retry"}:
            print_function("返回逐项编辑；当前输入将作为新的默认值。")
            continue
        print_function("已取消，原配置未修改。")
        return None


def print_palette(
    config: RenderConfig, print_function: PrintFunction = print
) -> None:
    print_function(f"黑白颜色数量：{len(config.levels)}（按最黑 → 最白排列）")
    print_function("序号 | 颜色    | 灰度 | 文字")
    for index, level in enumerate(config.levels):
        visible_text = json.dumps(level.text, ensure_ascii=False)
        print_function(
            f"{index + 1:>4} | {level.color} | {level.value:>4} | {visible_text}"
        )


def print_ascii_settings(
    config: RenderConfig,
    ascii_columns: int,
    print_function: PrintFunction = print,
) -> None:
    validate_ascii_resolution(ascii_columns, config.output_width)
    print_function("渲染模式：ASCII 轮廓")
    print_function(
        f"ASCII 分辨率：横向 {ascii_columns} 列（允许 {MIN_ASCII_COLUMNS}-"
        f"{MAX_ASCII_COLUMNS} 列）"
    )
    print_function(
        f"输出画布：{config.output_width}x{config.output_height} | "
        "固定白色 ASCII / 黑色背景"
    )


def quantize_grayscale(gray_array: np.ndarray, level_count: int) -> np.ndarray:
    """Map uint8 luminance to equally sized indices in 0..level_count-1."""

    _validate_level_count(level_count)
    array = np.asarray(gray_array)
    if array.ndim != 2:
        raise ValueError("灰度图像必须是二维数组。")
    if not (
        np.issubdtype(array.dtype, np.integer)
        or np.issubdtype(array.dtype, np.floating)
    ):
        raise ValueError("灰度图像数组必须包含实数。")
    if not np.isfinite(array).all():
        raise ValueError("灰度图像数组不能包含 NaN 或无穷值。")
    gray_uint16 = np.clip(array, 0, 255).astype(np.uint16, copy=False)
    return ((gray_uint16 * level_count) // 256).astype(np.uint8)


def compute_grid_size(
    source_width: int,
    source_height: int,
    target_columns: int,
    output_width: int,
    output_height: int,
) -> tuple[int, int]:
    """Calculate a bounded character grid while retaining source aspect ratio."""

    if min(source_width, source_height, target_columns, output_width, output_height) <= 0:
        raise ValueError("视频尺寸、输出尺寸和 target_columns 都必须为正数。")

    columns = min(source_width, target_columns, output_width)
    rows = max(1, round(source_height * columns / source_width))
    if rows > output_height:
        scale = output_height / rows
        columns = max(1, min(output_width, round(columns * scale)))
        rows = output_height
    return columns, rows


def validate_ascii_resolution(
    ascii_columns: int, output_width: int | None = None
) -> None:
    """Validate the only user-adjustable setting in ASCII mode."""

    if isinstance(ascii_columns, bool) or not isinstance(ascii_columns, int):
        raise ConfigurationError("ASCII 分辨率必须是整数列数。")
    if not MIN_ASCII_COLUMNS <= ascii_columns <= MAX_ASCII_COLUMNS:
        raise ConfigurationError(
            f"ASCII 分辨率必须在 {MIN_ASCII_COLUMNS} 到 "
            f"{MAX_ASCII_COLUMNS} 列之间。"
        )
    if output_width is not None and ascii_columns * MIN_ASCII_CELL_PIXELS > output_width:
        maximum_for_output = output_width // MIN_ASCII_CELL_PIXELS
        raise ConfigurationError(
            f"当前输出宽度 {output_width} 像素最多适合 {maximum_for_output} 列 ASCII；"
            "请降低 ASCII 分辨率或提高 output_width。"
        )


def compute_ascii_grid_size(
    source_width: int,
    source_height: int,
    ascii_columns: int,
    output_width: int,
    output_height: int,
) -> tuple[int, int]:
    """Return an aspect-correct grid for tall monospaced ASCII glyphs."""

    if min(source_width, source_height, output_width, output_height) <= 0:
        raise ValueError("视频尺寸和输出尺寸都必须为正数。")
    validate_ascii_resolution(ascii_columns, output_width)
    columns = ascii_columns
    rows = max(
        1,
        round(
            source_height
            * columns
            / source_width
            * ASCII_CELL_ASPECT
        ),
    )
    _, _, viewport_width, viewport_height = compute_ascii_viewport(
        source_width, source_height, output_width, output_height
    )
    if (
        columns * MIN_ASCII_CELL_PIXELS > viewport_width
        or rows * MIN_ASCII_CELL_PIXELS > viewport_height
    ):
        raise ConfigurationError(
            f"当前源画面比例在输出画布中只有 {viewport_width}x{viewport_height} 像素，"
            f"无法清晰容纳 {columns}x{rows} 的 ASCII 网格；请降低 ASCII 分辨率。"
        )
    return columns, rows


def compute_ascii_viewport(
    source_width: int,
    source_height: int,
    output_width: int,
    output_height: int,
) -> tuple[int, int, int, int]:
    """Fit the source aspect into the output canvas and return a centered viewport."""

    if min(source_width, source_height, output_width, output_height) <= 0:
        raise ValueError("视频尺寸和输出尺寸都必须为正数。")
    source_aspect = source_width / source_height
    output_aspect = output_width / output_height
    if output_aspect > source_aspect:
        viewport_height = output_height
        viewport_width = max(1, round(output_height * source_aspect))
    else:
        viewport_width = output_width
        viewport_height = max(1, round(output_width / source_aspect))
    offset_x = (output_width - viewport_width) // 2
    offset_y = (output_height - viewport_height) // 2
    return offset_x, offset_y, viewport_width, viewport_height


def compute_ascii_font_size(
    output_width: int, output_height: int, columns: int, rows: int
) -> int:
    """Choose a monospaced font size that fits inside one ASCII cell."""

    if min(output_width, output_height, columns, rows) <= 0:
        raise ValueError("输出尺寸和 ASCII 网格尺寸都必须为正数。")
    cell_width = output_width / columns
    cell_height = output_height / rows
    return max(4, int(min(cell_height * 0.9, cell_width / 0.62)))


def sobel_gradients(gray_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute Sobel x/y gradients without adding another dependency."""

    array = np.asarray(gray_grid)
    if array.ndim != 2 or array.size == 0:
        raise ValueError("ASCII 轮廓输入必须是非空二维灰度数组。")
    if not (
        np.issubdtype(array.dtype, np.integer)
        or np.issubdtype(array.dtype, np.floating)
    ):
        raise ValueError("ASCII 轮廓输入必须包含实数。")
    if not np.isfinite(array).all():
        raise ValueError("ASCII 轮廓输入不能包含 NaN 或无穷值。")

    source = np.clip(array, 0, 255).astype(np.float32, copy=False)
    padded = np.pad(source, 1, mode="edge")
    top_left = padded[:-2, :-2]
    top = padded[:-2, 1:-1]
    top_right = padded[:-2, 2:]
    left = padded[1:-1, :-2]
    right = padded[1:-1, 2:]
    bottom_left = padded[2:, :-2]
    bottom = padded[2:, 1:-1]
    bottom_right = padded[2:, 2:]

    gradient_x = (
        -top_left
        + top_right
        - 2 * left
        + 2 * right
        - bottom_left
        + bottom_right
    )
    gradient_y = (
        -top_left
        - 2 * top
        - top_right
        + bottom_left
        + 2 * bottom
        + bottom_right
    )
    return gradient_x, gradient_y


def _box_sum_3x3(mask: np.ndarray) -> np.ndarray:
    """Count true cells in each clipped 3x3 neighborhood."""

    array = np.asarray(mask, dtype=bool)
    if array.ndim != 2 or array.size == 0:
        raise ValueError("ASCII 局部方向输入必须是非空二维数组。")

    height, width = array.shape
    padded = np.pad(array, 1, mode="constant", constant_values=False)
    counts = np.zeros((height, width), dtype=np.uint8)
    for row_offset in range(3):
        for column_offset in range(3):
            counts += padded[
                row_offset : row_offset + height,
                column_offset : column_offset + width,
            ]
    return counts


def _suppress_ascii_junction_clusters(
    candidate_mask: np.ndarray,
    priority: np.ndarray,
) -> np.ndarray:
    """Keep one deterministic high-priority marker per local topology cluster."""

    candidates = np.asarray(candidate_mask, dtype=bool)
    priorities = np.asarray(priority)
    if (
        candidates.ndim != 2
        or candidates.size == 0
        or priorities.shape != candidates.shape
    ):
        raise ValueError("ASCII 拓扑候选和优先级必须是相同大小的非空二维数组。")

    height, width = candidates.shape
    cell_count = height * width
    flat_tie_break = cell_count - np.arange(cell_count, dtype=np.int64)
    flat_tie_break = flat_tie_break.reshape(candidates.shape)
    unique_priority = (
        priorities.astype(np.int64, copy=False) * (cell_count + 1)
        + flat_tie_break
    )
    unique_priority[~candidates] = -1

    radius = ASCII_JUNCTION_SUPPRESSION_RADIUS
    padded = np.pad(
        unique_priority,
        radius,
        mode="constant",
        constant_values=-1,
    )
    local_maximum = np.full(candidates.shape, -1, dtype=np.int64)
    for row_offset in range(radius * 2 + 1):
        for column_offset in range(radius * 2 + 1):
            np.maximum(
                local_maximum,
                padded[
                    row_offset : row_offset + height,
                    column_offset : column_offset + width,
                ],
                out=local_maximum,
            )
    return candidates & (unique_priority == local_maximum)


def _classify_ascii_junctions(
    direction_indices: np.ndarray,
    weak_edge_mask: np.ndarray,
    strong_edge_mask: np.ndarray,
) -> np.ndarray:
    """Mark local two-, three-, and four-direction topology as +, *, or #."""

    directions = np.asarray(direction_indices)
    weak_edges = np.asarray(weak_edge_mask, dtype=bool)
    strong_edges = np.asarray(strong_edge_mask, dtype=bool)
    if (
        directions.ndim != 2
        or directions.size == 0
        or directions.shape != weak_edges.shape
        or directions.shape != strong_edges.shape
    ):
        raise ValueError("ASCII 方向、弱轮廓和强轮廓数组必须是相同大小的非空二维数组。")

    direction_votes = np.stack(
        [
            _box_sum_3x3(weak_edges & (directions == direction_index))
            for direction_index in range(len(ASCII_CONTOUR_GLYPHS))
        ],
        axis=0,
    )
    maximum_vote = direction_votes.max(axis=0)
    active_directions = (direction_votes >= 2) & (
        direction_votes * 2 >= maximum_vote[np.newaxis, :, :]
    )
    active_count = np.count_nonzero(active_directions, axis=0)
    local_weak_count = _box_sum_3x3(weak_edges)
    local_strong_count = _box_sum_3x3(strong_edges)
    junction_candidates = (
        (local_weak_count >= 4)
        & (local_strong_count >= 1)
        & (active_count >= 2)
        & (weak_edges | (active_count >= 3))
    )
    priority = (
        active_count * 100
        + strong_edges.astype(np.uint8) * 20
        + weak_edges.astype(np.uint8) * 10
        + maximum_vote
    )
    junction_mask = _suppress_ascii_junction_clusters(
        junction_candidates,
        priority,
    )

    junctions = np.full(directions.shape, "", dtype="<U1")
    junctions[junction_mask & (active_count == 2)] = ASCII_COMPLEX_GLYPHS[0]
    junctions[junction_mask & (active_count == 3)] = ASCII_COMPLEX_GLYPHS[1]
    junctions[junction_mask & (active_count >= 4)] = ASCII_COMPLEX_GLYPHS[2]
    return junctions


def select_ascii_characters(gray_grid: np.ndarray) -> np.ndarray:
    """Select fixed brightness, contour, and local-topology ASCII glyphs."""

    array = np.asarray(gray_grid)
    if array.ndim != 2 or array.size == 0:
        raise ValueError("ASCII 字符输入必须是非空二维灰度数组。")
    if not (
        np.issubdtype(array.dtype, np.integer)
        or np.issubdtype(array.dtype, np.floating)
    ):
        raise ValueError("ASCII 字符输入必须包含实数。")
    if not np.isfinite(array).all():
        raise ValueError("ASCII 字符输入不能包含 NaN 或无穷值。")
    gray_uint16 = np.clip(array, 0, 255).astype(np.uint16, copy=False)
    ramp = np.asarray(list(ASCII_BRIGHTNESS_RAMP), dtype="<U1")
    brightness_indices = (gray_uint16 * len(ramp)) // 256
    characters = ramp[brightness_indices].copy()

    gradient_x, gradient_y = sobel_gradients(gray_uint16)
    magnitude = np.hypot(gradient_x, gradient_y)
    nonzero_magnitude = magnitude[magnitude > 0]
    if nonzero_magnitude.size == 0:
        return characters

    adaptive_threshold = float(np.percentile(nonzero_magnitude, 70))
    strong_edge_threshold = max(ASCII_EDGE_MIN_MAGNITUDE, adaptive_threshold)
    strong_edge_mask = magnitude >= strong_edge_threshold
    if not strong_edge_mask.any():
        return characters
    weak_edge_threshold = max(
        ASCII_WEAK_EDGE_MIN_MAGNITUDE,
        strong_edge_threshold * ASCII_WEAK_EDGE_RATIO,
    )
    weak_edge_mask = magnitude >= weak_edge_threshold

    tangent_degrees = (
        np.degrees(np.arctan2(gradient_y, gradient_x)) + 90.0
    ) % 180.0
    direction_indices = np.zeros(characters.shape, dtype=np.uint8)
    direction_indices[
        (tangent_degrees >= 22.5) & (tangent_degrees < 67.5)
    ] = 1
    direction_indices[
        (tangent_degrees >= 67.5) & (tangent_degrees < 112.5)
    ] = 2
    direction_indices[
        (tangent_degrees >= 112.5) & (tangent_degrees < 157.5)
    ] = 3

    contour_lookup = np.asarray(ASCII_CONTOUR_GLYPHS, dtype="<U1")
    contour_characters = contour_lookup[direction_indices]
    characters[strong_edge_mask] = contour_characters[strong_edge_mask]

    junction_characters = _classify_ascii_junctions(
        direction_indices,
        weak_edge_mask,
        strong_edge_mask,
    )
    junction_mask = junction_characters != ""
    characters[junction_mask] = junction_characters[junction_mask]
    return characters


def render_ascii_frame(
    gray_array: np.ndarray,
    config: RenderConfig,
    font: ImageFont.ImageFont,
    ascii_columns: int,
) -> Image.Image:
    """Render one frame as fixed white contour-aware ASCII on black."""

    source = np.asarray(gray_array)
    if source.ndim != 2 or source.size == 0:
        raise ValueError("待渲染 ASCII 帧必须是非空二维灰度图。")
    source_uint8 = np.clip(source, 0, 255).astype(np.uint8, copy=False)
    source_height, source_width = source_uint8.shape
    columns, rows = compute_ascii_grid_size(
        source_width,
        source_height,
        ascii_columns,
        config.output_width,
        config.output_height,
    )
    viewport_x, viewport_y, viewport_width, viewport_height = compute_ascii_viewport(
        source_width,
        source_height,
        config.output_width,
        config.output_height,
    )

    resampling = getattr(Image, "Resampling", Image).LANCZOS
    reduced_image = Image.fromarray(source_uint8).resize(
        (columns, rows), resample=resampling
    )
    character_grid = select_ascii_characters(np.asarray(reduced_image))
    output_image = Image.new(
        "RGB", (config.output_width, config.output_height), "black"
    )
    glyph_mask_cache: dict[tuple[str, int, int], Image.Image] = {}

    for row in range(rows):
        y0 = viewport_y + row * viewport_height // rows
        y1 = viewport_y + (row + 1) * viewport_height // rows
        for column in range(columns):
            character = str(character_grid[row, column])
            if character == " ":
                continue
            x0 = viewport_x + column * viewport_width // columns
            x1 = viewport_x + (column + 1) * viewport_width // columns
            cell_width = x1 - x0
            cell_height = y1 - y0
            cache_key = (character, cell_width, cell_height)
            glyph_mask = glyph_mask_cache.get(cache_key)
            if glyph_mask is None:
                glyph_mask = Image.new("L", (cell_width, cell_height), 0)
                glyph_draw = ImageDraw.Draw(glyph_mask)
                try:
                    bounding_box = glyph_draw.textbbox(
                        (0, 0), character, font=font
                    )
                except AttributeError:
                    try:
                        bounding_box = font.getbbox(character)
                    except AttributeError:
                        text_size = glyph_draw.textsize(character, font=font)
                        bounding_box = (0, 0, text_size[0], text_size[1])
                text_width = bounding_box[2] - bounding_box[0]
                text_height = bounding_box[3] - bounding_box[1]
                text_x = (cell_width - text_width) / 2 - bounding_box[0]
                text_y = (cell_height - text_height) / 2 - bounding_box[1]
                glyph_draw.text(
                    (round(text_x), round(text_y)),
                    character,
                    fill=255,
                    font=font,
                )
                glyph_mask_cache[cache_key] = glyph_mask
            output_image.paste((255, 255, 255), (x0, y0), glyph_mask)

    return output_image


def render_grayscale_frame(
    gray_array: np.ndarray,
    config: RenderConfig,
    font: ImageFont.ImageFont,
) -> Image.Image:
    """Render one grayscale frame as palette-colored text blocks."""

    source = np.asarray(gray_array)
    if source.ndim != 2:
        raise ValueError("待渲染帧必须是二维灰度图。")
    if source.size == 0:
        raise ValueError("待渲染帧不能为空。")
    source_uint8 = np.clip(source, 0, 255).astype(np.uint8, copy=False)
    source_height, source_width = source_uint8.shape
    columns, rows = compute_grid_size(
        source_width,
        source_height,
        config.target_columns,
        config.output_width,
        config.output_height,
    )

    resampling = getattr(Image, "Resampling", Image).LANCZOS
    reduced_image = Image.fromarray(source_uint8).resize(
        (columns, rows), resample=resampling
    )
    level_indices = quantize_grayscale(np.asarray(reduced_image), len(config.levels))

    output_image = Image.new("RGB", (config.output_width, config.output_height), "white")
    cell_cache: dict[tuple[int, int, int], Image.Image] = {}

    for row in range(rows):
        y0 = row * config.output_height // rows
        y1 = (row + 1) * config.output_height // rows
        for column in range(columns):
            x0 = column * config.output_width // columns
            x1 = (column + 1) * config.output_width // columns
            level_index = int(level_indices[row, column])
            level = config.levels[level_index]
            cell_width = x1 - x0
            cell_height = y1 - y0
            cache_key = (level_index, cell_width, cell_height)
            cached_cell = cell_cache.get(cache_key)
            if cached_cell is not None:
                output_image.paste(cached_cell, (x0, y0))
                continue

            background = (level.value, level.value, level.value)
            cell_image = Image.new("RGB", (cell_width, cell_height), background)
            if level.text:
                cell_draw = ImageDraw.Draw(cell_image)
                text_color = "white" if level.value < 128 else "black"
                try:
                    bounding_box = cell_draw.textbbox((0, 0), level.text, font=font)
                except AttributeError:
                    try:
                        bounding_box = font.getbbox(level.text)
                    except AttributeError:
                        text_size = cell_draw.textsize(level.text, font=font)
                        bounding_box = (0, 0, text_size[0], text_size[1])
                text_width = bounding_box[2] - bounding_box[0]
                text_height = bounding_box[3] - bounding_box[1]
                text_x = (cell_width - text_width) / 2 - bounding_box[0]
                text_y = (cell_height - text_height) / 2 - bounding_box[1]
                cell_draw.text(
                    (round(text_x), round(text_y)),
                    level.text,
                    fill=text_color,
                    font=font,
                )
            cell_cache[cache_key] = cell_image
            output_image.paste(cell_image, (x0, y0))

    return output_image


def _resolve_config_path_value(value: str, config_directory: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = config_directory / path
    return path.resolve()


def load_font(
    config: RenderConfig,
    config_directory: Path,
    print_function: PrintFunction = print,
    font_size: int | None = None,
    prefer_monospace: bool = False,
    use_configured_font: bool = True,
) -> ImageFont.ImageFont:
    """Load an explicit font or a platform-appropriate fallback."""

    requested_font_size = config.font_size if font_size is None else font_size
    if requested_font_size <= 0:
        raise ConfigurationError("字体大小必须是正整数。")

    if use_configured_font and config.font_path is not None:
        font_path = _resolve_config_path_value(config.font_path, config_directory)
        if not font_path.is_file():
            raise ConfigurationError(f"找不到字体文件：{font_path}。")
        try:
            font = ImageFont.truetype(str(font_path), requested_font_size)
        except OSError as error:
            raise ConfigurationError(f"无法加载字体文件：{font_path}。") from error
        print_function(f"字体：{font_path}")
        return font

    windows_directory = Path(os.environ.get("WINDIR", r"C:\Windows"))
    monospace_candidates = [
        windows_directory / "Fonts" / "consola.ttf",
        windows_directory / "Fonts" / "CascadiaMono.ttf",
        windows_directory / "Fonts" / "cour.ttf",
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
    ]
    general_candidates = [
        windows_directory / "Fonts" / "simhei.ttf",
        windows_directory / "Fonts" / "msyh.ttc",
        windows_directory / "Fonts" / "simsun.ttc",
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    font_candidates = (
        monospace_candidates + general_candidates
        if prefer_monospace
        else general_candidates + monospace_candidates
    )
    for font_candidate in font_candidates:
        if not font_candidate.is_file():
            continue
        try:
            font = ImageFont.truetype(str(font_candidate), requested_font_size)
            print_function(f"字体：{font_candidate}")
            return font
        except OSError:
            continue

    fallback_names = (
        ("consola.ttf", "cour.ttf", "arial.ttf", "simhei.ttf")
        if prefer_monospace
        else ("simhei.ttf", "arial.ttf", "consola.ttf")
    )
    for font_name in fallback_names:
        try:
            font = ImageFont.truetype(font_name, requested_font_size)
            print_function(f"字体：{font_name}")
            return font
        except OSError:
            continue

    print_function("警告：使用 Pillow 默认字体，中文可能无法正确显示。")
    return ImageFont.load_default()


def process_video(
    config: RenderConfig,
    config_path: Path,
    input_override: str | None = None,
    output_override: str | None = None,
    overwrite: bool = False,
    print_function: PrintFunction = print,
    ascii_columns: int | None = None,
) -> Path:
    """Stream-process one video and atomically publish the silent MP4 output."""

    if ascii_columns is not None:
        validate_ascii_resolution(ascii_columns, config.output_width)

    try:
        import cv2
    except ImportError as error:
        raise RuntimeError(
            "缺少 OpenCV；请安装 requirements.txt 中的依赖。"
        ) from error

    config_directory = config_path.resolve().parent
    input_path = (
        Path(input_override).expanduser().resolve()
        if input_override is not None
        else _resolve_config_path_value(config.input_video_path, config_directory)
    )
    output_path = (
        Path(output_override).expanduser().resolve()
        if output_override is not None
        else _resolve_config_path_value(config.output_video_path, config_directory)
    )

    if not input_path.is_file():
        raise FileNotFoundError(f"找不到输入视频：{input_path}。")
    if input_path == output_path:
        raise ValueError("输入和输出视频不能是同一个文件。")
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"输出文件已存在：{output_path}。如需覆盖，请添加 --overwrite。"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"OpenCV 无法打开输入视频：{input_path}。")

    writer = None
    temporary_output_path: Path | None = None
    frame_count = 0
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not np.isfinite(fps) or fps <= 0:
            raise RuntimeError(f"输入视频的 FPS 无效：{fps!r}。")

        has_frame, frame = capture.read()
        if not has_frame or frame is None:
            raise RuntimeError("输入视频不包含可读取的视频帧。")
        source_height, source_width = frame.shape[:2]
        if ascii_columns is None:
            columns, rows = compute_grid_size(
                source_width,
                source_height,
                config.target_columns,
                config.output_width,
                config.output_height,
            )
            font = load_font(config, config_directory, print_function)
            mode_label = f"文字色块 | {len(config.levels)} 级灰度"
        else:
            columns, rows = compute_ascii_grid_size(
                source_width,
                source_height,
                ascii_columns,
                config.output_width,
                config.output_height,
            )
            _, _, viewport_width, viewport_height = compute_ascii_viewport(
                source_width,
                source_height,
                config.output_width,
                config.output_height,
            )
            ascii_font_size = compute_ascii_font_size(
                viewport_width,
                viewport_height,
                columns,
                rows,
            )
            font = load_font(
                config,
                config_directory,
                print_function,
                font_size=ascii_font_size,
                prefer_monospace=True,
                use_configured_font=False,
            )
            mode_label = (
                f"ASCII 轮廓 | {ascii_columns} 列 | "
                f"等比画面 {viewport_width}x{viewport_height}"
            )

        with tempfile.NamedTemporaryFile(
            prefix=".video-render-",
            suffix=output_path.suffix or ".mp4",
            dir=output_path.parent,
            delete=False,
        ) as temporary_file:
            temporary_output_path = Path(temporary_file.name)
        temporary_output_path.unlink()

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(temporary_output_path),
            fourcc,
            fps,
            (config.output_width, config.output_height),
        )
        if not writer.isOpened():
            raise RuntimeError(
                f"OpenCV 无法创建输出视频：{temporary_output_path}。"
            )

        total_label = str(total_frames) if total_frames > 0 else "未知"
        print_function(
            f"开始处理：{input_path} | {fps:g} FPS | {total_label} 帧 | "
            f"字符网格 {columns}x{rows} | {mode_label}"
        )

        while has_frame and frame is not None:
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if ascii_columns is None:
                rendered_image = render_grayscale_frame(gray_frame, config, font)
            else:
                rendered_image = render_ascii_frame(
                    gray_frame, config, font, ascii_columns
                )
            rendered_bgr = cv2.cvtColor(np.asarray(rendered_image), cv2.COLOR_RGB2BGR)
            writer.write(rendered_bgr)
            frame_count += 1
            if frame_count == 1 or frame_count % 100 == 0:
                print_function(f"已处理 {frame_count}/{total_label} 帧……")
            has_frame, frame = capture.read()

        writer.release()
        writer = None
        capture.release()
        if frame_count == 0:
            raise RuntimeError("没有成功写入任何视频帧。")
        if not temporary_output_path.is_file() or temporary_output_path.stat().st_size == 0:
            raise RuntimeError("视频编码完成，但临时输出文件为空。")
        if output_path.exists() and not overwrite:
            raise FileExistsError(
                f"处理期间输出文件已出现：{output_path}；未覆盖该文件。"
            )
        os.replace(temporary_output_path, output_path)
        temporary_output_path = None
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if temporary_output_path is not None and temporary_output_path.exists():
            temporary_output_path.unlink()

    print_function(f"处理完成：{frame_count} 帧，输出到 {output_path}")
    print_function("提示：当前版本沿用原脚本行为，输出视频不包含原音轨。")
    return output_path


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="把视频渲染成文字色块或自动轮廓 ASCII 视频。"
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="配置文件路径（默认：脚本同目录的 config.json）。",
    )
    parser.add_argument(
        "--configure",
        action="store_true",
        help="交互式设置灰度级数并逐级修改文字，然后退出。",
    )
    parser.add_argument(
        "--levels",
        type=int,
        help="与 --configure 一起使用，直接指定新的灰度级数。",
    )
    parser.add_argument(
        "--show-palette",
        action="store_true",
        help="只校验并显示当前颜色/文字映射，不处理视频。",
    )
    parser.add_argument(
        "--ascii",
        type=int,
        metavar="COLUMNS",
        help=(
            f"启用自动轮廓 ASCII 模式并设置横向字符分辨率（"
            f"{MIN_ASCII_COLUMNS}-{MAX_ASCII_COLUMNS} 列，推荐 "
            f"{DEFAULT_ASCII_COLUMNS}）。"
        ),
    )
    parser.add_argument("--input", help="本次运行临时覆盖输入视频路径。")
    parser.add_argument("--output", help="本次运行临时覆盖输出视频路径。")
    parser.add_argument(
        "--overwrite", action="store_true", help="允许覆盖已存在的输出视频。"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_argument_parser()
    arguments = parser.parse_args(argv)
    if arguments.levels is not None and not arguments.configure:
        parser.error("--levels 只能与 --configure 一起使用。")
    if arguments.configure and arguments.ascii is not None:
        parser.error("--configure 编辑文字色板，不能与 --ascii 同时使用。")
    if arguments.show_palette and arguments.ascii is not None:
        parser.error("--show-palette 只用于文字色块模式，不能与 --ascii 同时使用。")

    config_path = Path(arguments.config).expanduser().resolve()
    try:
        if arguments.configure:
            configure_interactively(config_path, arguments.levels)
            return 0

        config = load_config(config_path)
        if arguments.show_palette:
            print_palette(config)
            return 0

        if arguments.ascii is None:
            print_palette(config)
        else:
            print_ascii_settings(config, arguments.ascii)

        process_video(
            config,
            config_path,
            input_override=arguments.input,
            output_override=arguments.output,
            overwrite=arguments.overwrite,
            ascii_columns=arguments.ascii,
        )
        return 0
    except (ConfigurationError, FileNotFoundError, OSError, RuntimeError, ValueError) as error:
        print(f"错误：{error}", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        print("\n操作已取消。", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())

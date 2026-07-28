import copy
import io
import json
import os
import string
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageFont

import main


class PaletteTests(unittest.TestCase):
    def test_generates_five_even_grayscale_colors(self):
        entries = main.generate_palette_entries(5, ["黑", "深", "中", "浅", "白"])

        self.assertEqual(
            [entry["color"] for entry in entries],
            ["#000000", "#404040", "#808080", "#BFBFBF", "#FFFFFF"],
        )

    def test_generates_ten_even_grayscale_colors(self):
        entries = main.generate_palette_entries(10, main.DEFAULT_LEVEL_TEXTS)

        self.assertEqual(
            [entry["color"] for entry in entries],
            [
                "#000000",
                "#1C1C1C",
                "#393939",
                "#555555",
                "#717171",
                "#8E8E8E",
                "#AAAAAA",
                "#C6C6C6",
                "#E3E3E3",
                "#FFFFFF",
            ],
        )

    def test_five_level_quantization_boundaries(self):
        source = np.array(
            [[0, 51, 52, 102, 103, 153, 154, 204, 205, 255]], dtype=np.uint8
        )

        actual = main.quantize_grayscale(source, 5)

        np.testing.assert_array_equal(actual, [[0, 0, 1, 1, 2, 2, 3, 3, 4, 4]])

    def test_all_input_values_are_monotonic_and_in_range_for_every_supported_count(self):
        values = np.arange(256, dtype=np.uint8).reshape(1, -1)

        for level_count in range(main.MIN_LEVELS, main.MAX_LEVELS + 1):
            with self.subTest(level_count=level_count):
                result = main.quantize_grayscale(values, level_count)
                expected = (
                    np.arange(256, dtype=np.uint16) * level_count // 256
                ).astype(np.uint8)
                self.assertEqual(int(result[0, 0]), 0)
                self.assertEqual(int(result[0, -1]), level_count - 1)
                self.assertGreaterEqual(int(result.min()), 0)
                self.assertLess(int(result.max()), level_count)
                self.assertTrue(np.all(np.diff(result.astype(np.int16)) >= 0))
                np.testing.assert_array_equal(result[0], expected)

    def test_nonfinite_grayscale_values_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "NaN"):
            main.quantize_grayscale(np.array([[np.nan]], dtype=float), 5)

    def test_text_mapping_is_resampled_across_new_range(self):
        texts = [str(index) for index in range(10)]

        self.assertEqual(main.resize_text_mapping(texts, 5), ["0", "2", "5", "7", "9"])


class ConfigurationTests(unittest.TestCase):
    def test_default_configuration_is_valid(self):
        config = main.validate_config_data(copy.deepcopy(main.DEFAULT_CONFIG_DATA))

        self.assertEqual(len(config.levels), 10)
        self.assertEqual([level.text for level in config.levels], main.DEFAULT_LEVEL_TEXTS)

    def test_direct_text_edits_allow_empty_and_multiple_characters(self):
        data = copy.deepcopy(main.DEFAULT_CONFIG_DATA)
        data["levels"] = main.generate_palette_entries(5, ["黑", "暗处", "", "亮", "白"])

        config = main.validate_config_data(data)

        self.assertEqual([level.text for level in config.levels], ["黑", "暗处", "", "亮", "白"])

    def test_nonuniform_color_is_rejected(self):
        data = copy.deepcopy(main.DEFAULT_CONFIG_DATA)
        data["levels"][1]["color"] = "#202020"

        with self.assertRaisesRegex(main.ConfigurationError, "等间距灰阶"):
            main.validate_config_data(data)

    def test_control_characters_in_text_are_rejected(self):
        data = copy.deepcopy(main.DEFAULT_CONFIG_DATA)
        data["levels"][0]["text"] = "两\n行"

        with self.assertRaisesRegex(main.ConfigurationError, "控制字符"):
            main.validate_config_data(data)

    def test_odd_output_dimensions_are_rejected_before_encoding(self):
        data = copy.deepcopy(main.DEFAULT_CONFIG_DATA)
        data["output_width"] = 65
        data["output_height"] = 37

        with self.assertRaisesRegex(main.ConfigurationError, "必须是偶数"):
            main.validate_config_data(data)

    def test_interactive_editor_changes_count_and_every_text(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = Path(temporary_directory) / "config.json"
            main.save_config(config_path, copy.deepcopy(main.DEFAULT_CONFIG_DATA))
            answers = iter(["黑", "暗", "中", "亮", "白", "y"])

            main.configure_interactively(
                config_path,
                requested_level_count=5,
                input_function=lambda _prompt: next(answers),
                print_function=lambda _message: None,
            )
            config = main.load_config(config_path)

        self.assertEqual(len(config.levels), 5)
        self.assertEqual([level.text for level in config.levels], ["黑", "暗", "中", "亮", "白"])
        self.assertEqual(config.levels[0].color, "#000000")
        self.assertEqual(config.levels[-1].color, "#FFFFFF")

    def test_cancelled_editor_does_not_change_the_config_file(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = Path(temporary_directory) / "config.json"
            main.save_config(config_path, copy.deepcopy(main.DEFAULT_CONFIG_DATA))
            original_bytes = config_path.read_bytes()
            answers = iter(["新黑", "新暗", "新中", "新亮", "新白", ""])

            result = main.configure_interactively(
                config_path,
                requested_level_count=5,
                input_function=lambda _prompt: next(answers),
                print_function=lambda _message: None,
            )

            self.assertIsNone(result)
            self.assertEqual(config_path.read_bytes(), original_bytes)

    def test_explicit_level_count_can_repair_a_broken_mapping(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = Path(temporary_directory) / "config.json"
            broken_data = copy.deepcopy(main.DEFAULT_CONFIG_DATA)
            broken_data["levels"] = []
            config_path.write_text(
                json.dumps(broken_data, ensure_ascii=False), encoding="utf-8"
            )
            answers = iter(["黑", "暗", "中", "亮", "白", "y"])

            main.configure_interactively(
                config_path,
                requested_level_count=5,
                input_function=lambda _prompt: next(answers),
                print_function=lambda _message: None,
            )
            repaired = main.load_config(config_path)

        self.assertEqual([level.text for level in repaired.levels], ["黑", "暗", "中", "亮", "白"])

    def test_show_palette_does_not_require_an_input_video(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = Path(temporary_directory) / "config.json"
            main.save_config(config_path, copy.deepcopy(main.DEFAULT_CONFIG_DATA))
            stdout = io.StringIO()

            with redirect_stdout(stdout):
                result = main.main(["--config", str(config_path), "--show-palette"])

        self.assertEqual(result, 0)
        self.assertIn("黑白颜色数量：10", stdout.getvalue())

    def test_import_has_no_workspace_side_effects(self):
        project_root = Path(main.__file__).resolve().parent
        with tempfile.TemporaryDirectory() as temporary_directory:
            environment = os.environ.copy()
            environment["PYTHONPATH"] = str(project_root)
            result = subprocess.run(
                [sys.executable, "-B", "-c", "import main"],
                cwd=temporary_directory,
                env=environment,
                capture_output=True,
                text=True,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(list(Path(temporary_directory).iterdir()), [])


class RenderingTests(unittest.TestCase):
    def test_rendered_blocks_use_the_expected_five_level_palette(self):
        data = copy.deepcopy(main.DEFAULT_CONFIG_DATA)
        data.update(
            {
                "output_width": 100,
                "output_height": 10,
                "target_columns": 10,
                "font_size": 8,
                "levels": main.generate_palette_entries(5, ["", "", "", "", ""]),
            }
        )
        config = main.validate_config_data(data)
        source = np.array(
            [[0, 51, 52, 102, 103, 153, 154, 204, 205, 255]], dtype=np.uint8
        )

        rendered = np.asarray(
            main.render_grayscale_frame(source, config, ImageFont.load_default())
        )
        sampled_values = [int(rendered[5, column * 10 + 5, 0]) for column in range(10)]

        self.assertEqual(sampled_values, [0, 0, 64, 64, 128, 128, 191, 191, 255, 255])

    def test_long_text_is_clipped_to_its_own_block(self):
        data = copy.deepcopy(main.DEFAULT_CONFIG_DATA)
        data.update(
            {
                "output_width": 40,
                "output_height": 20,
                "target_columns": 2,
                "font_size": 20,
                "levels": main.generate_palette_entries(
                    5, ["", "", "", "", "很长的白色文字"]
                ),
            }
        )
        config = main.validate_config_data(data)
        source = np.array([[200, 255]], dtype=np.uint8)

        rendered = np.asarray(
            main.render_grayscale_frame(source, config, ImageFont.load_default())
        )

        self.assertTrue(np.all(rendered[:, :20] == 191))


class AsciiRenderingTests(unittest.TestCase):
    def _ascii_config(self):
        data = copy.deepcopy(main.DEFAULT_CONFIG_DATA)
        data.update(
            {
                "output_width": 320,
                "output_height": 180,
                "target_columns": 40,
                "font_size": 12,
            }
        )
        return main.validate_config_data(data)

    def test_ascii_resolution_range_is_40_through_240(self):
        main.validate_ascii_resolution(40, 1920)
        main.validate_ascii_resolution(240, 1920)

        for invalid_value in (39, 241, 120.5, True):
            with self.subTest(invalid_value=invalid_value):
                with self.assertRaises(main.ConfigurationError):
                    main.validate_ascii_resolution(invalid_value, 1920)

    def test_ascii_resolution_must_fit_output_width(self):
        with self.assertRaisesRegex(main.ConfigurationError, "最多适合"):
            main.validate_ascii_resolution(100, 320)

    def test_ascii_cell_width_boundaries_are_exact(self):
        main.validate_ascii_resolution(40, 160)
        main.validate_ascii_resolution(240, 960)

        for columns, output_width in ((40, 158), (240, 958)):
            with self.subTest(columns=columns, output_width=output_width):
                with self.assertRaisesRegex(main.ConfigurationError, "最多适合"):
                    main.validate_ascii_resolution(columns, output_width)

    def test_ascii_grid_compensates_for_tall_characters(self):
        columns, rows = main.compute_ascii_grid_size(
            1920, 1080, 120, 1920, 1080
        )

        self.assertEqual((columns, rows), (120, 34))

    def test_requested_ascii_columns_are_kept_for_small_source_frames(self):
        columns, rows = main.compute_ascii_grid_size(32, 18, 40, 320, 180)

        self.assertEqual(columns, 40)
        self.assertEqual(rows, 11)

    def test_ascii_viewport_letterboxes_mismatched_output_aspect(self):
        viewport = main.compute_ascii_viewport(1920, 1080, 320, 240)

        self.assertEqual(viewport, (0, 30, 320, 180))

    def test_ascii_resolution_must_fit_the_letterboxed_source_area(self):
        with self.assertRaisesRegex(main.ConfigurationError, "降低 ASCII 分辨率"):
            main.compute_ascii_grid_size(1080, 1920, 240, 1920, 1080)

    def test_flat_dark_and_bright_fields_use_fixed_ramp_endpoints(self):
        dark = main.select_ascii_characters(np.zeros((5, 5), dtype=np.uint8))
        bright = main.select_ascii_characters(np.full((5, 5), 255, dtype=np.uint8))

        self.assertTrue(np.all(dark == " "))
        self.assertTrue(np.all(bright == "@"))

    def test_brightness_ramp_has_fixed_punctuation_letters_and_digits(self):
        ramp = main.ASCII_BRIGHTNESS_RAMP

        self.assertTrue(set(ramp) & set(string.punctuation))
        self.assertTrue(any(character.isalpha() for character in ramp))
        self.assertTrue(any(character.isdigit() for character in ramp))
        self.assertFalse(
            set(ramp)
            & (set(main.ASCII_CONTOUR_GLYPHS) | set(main.ASCII_COMPLEX_GLYPHS))
        )

    def test_every_brightness_bucket_uses_its_fixed_glyph(self):
        ramp = main.ASCII_BRIGHTNESS_RAMP
        for index, expected_character in enumerate(ramp):
            with self.subTest(index=index, character=expected_character):
                value = min(255, (index * 256 + 128) // len(ramp))
                source = np.full((5, 5), value, dtype=np.uint8)

                characters = main.select_ascii_characters(source)

                self.assertTrue(np.all(characters == expected_character))

    def test_vertical_contour_uses_vertical_glyph(self):
        source = np.zeros((9, 9), dtype=np.uint8)
        source[:, 5:] = 255

        characters = main.select_ascii_characters(source)

        self.assertIn("|", set(characters.ravel()))

    def test_horizontal_contour_uses_horizontal_glyph(self):
        source = np.zeros((9, 9), dtype=np.uint8)
        source[5:, :] = 255

        characters = main.select_ascii_characters(source)

        self.assertIn("-", set(characters.ravel()))

    def test_both_diagonal_contours_use_their_matching_glyphs(self):
        backslash_source = np.tri(11, 11, k=0, dtype=np.uint8) * 255
        slash_source = np.fliplr(backslash_source)

        backslash_characters = main.select_ascii_characters(backslash_source)
        slash_characters = main.select_ascii_characters(slash_source)
        inverse_characters = main.select_ascii_characters(255 - backslash_source)

        self.assertIn("\\", set(backslash_characters.ravel()))
        self.assertNotIn("/", set(backslash_characters.ravel()))
        self.assertIn("/", set(slash_characters.ravel()))
        self.assertNotIn("\\", set(slash_characters.ravel()))
        self.assertIn("\\", set(inverse_characters.ravel()))

    def test_local_direction_votes_classify_two_three_and_four_way_detail(self):
        coordinates = [
            (2, 2),
            (2, 3),
            (2, 4),
            (3, 2),
            (3, 4),
            (4, 2),
            (4, 3),
            (4, 4),
        ]
        for direction_count, expected_character in ((2, "+"), (3, "*"), (4, "#")):
            with self.subTest(direction_count=direction_count):
                directions = np.zeros((7, 7), dtype=np.uint8)
                weak_edges = np.zeros((7, 7), dtype=bool)
                strong_edges = np.zeros((7, 7), dtype=bool)
                for direction_index in range(direction_count):
                    for row, column in coordinates[
                        direction_index * 2 : direction_index * 2 + 2
                    ]:
                        directions[row, column] = direction_index
                        weak_edges[row, column] = True
                strong_edges[coordinates[0]] = True

                junctions = main._classify_ascii_junctions(
                    directions, weak_edges, strong_edges
                )

                selected = junctions[junctions != ""]
                self.assertEqual(selected.tolist(), [expected_character])

    def test_local_direction_votes_do_not_promote_one_direction_or_weak_noise(self):
        directions = np.zeros((7, 7), dtype=np.uint8)
        weak_edges = np.zeros((7, 7), dtype=bool)
        strong_edges = np.zeros((7, 7), dtype=bool)
        for row, column in ((2, 2), (2, 3), (3, 2), (3, 3)):
            weak_edges[row, column] = True
        strong_edges[2, 2] = True

        one_direction = main._classify_ascii_junctions(
            directions, weak_edges, strong_edges
        )
        no_strong_anchor = main._classify_ascii_junctions(
            directions, weak_edges, np.zeros_like(strong_edges)
        )

        self.assertTrue(np.all(one_direction == ""))
        self.assertTrue(np.all(no_strong_anchor == ""))

    def test_junction_cluster_suppression_keeps_one_local_priority_maximum(self):
        candidates = np.zeros((9, 9), dtype=bool)
        candidates[2:7, 2:7] = True
        priority = np.ones((9, 9), dtype=np.uint16)
        priority[4, 4] = 10

        selected = main._suppress_ascii_junction_clusters(candidates, priority)

        self.assertEqual(int(np.count_nonzero(selected)), 1)
        self.assertTrue(selected[4, 4])

    def test_quadrant_corner_uses_automatic_complex_glyph(self):
        source = np.zeros((15, 15), dtype=np.uint8)
        source[7:, 7:] = 255

        characters = main.select_ascii_characters(source)

        complex_positions = np.argwhere(
            np.isin(characters, list(main.ASCII_COMPLEX_GLYPHS))
        )
        self.assertGreater(len(complex_positions), 0)
        self.assertLessEqual(len(complex_positions), 2)
        for row, column in complex_positions:
            local_source = source[
                max(0, row - 1) : row + 2,
                max(0, column - 1) : column + 2,
            ]
            self.assertNotEqual(int(local_source.min()), int(local_source.max()))

    def test_thin_cross_uses_one_center_marker_without_plus_cluster(self):
        source = np.zeros((15, 15), dtype=np.uint8)
        source[7, :] = 255
        source[:, 7] = 255

        characters = main.select_ascii_characters(source)
        complex_positions = np.argwhere(
            np.isin(characters, list(main.ASCII_COMPLEX_GLYPHS))
        )

        self.assertEqual(complex_positions.tolist(), [[7, 7]])
        self.assertEqual(characters[7, 7], "#")

    def test_selected_characters_always_use_the_fixed_internal_set(self):
        source = np.arange(121, dtype=np.uint8).reshape(11, 11) * 2
        characters = main.select_ascii_characters(source)
        allowed = (
            set(main.ASCII_BRIGHTNESS_RAMP)
            | set(main.ASCII_CONTOUR_GLYPHS)
            | set(main.ASCII_COMPLEX_GLYPHS)
        )

        self.assertLessEqual(set(characters.ravel()), allowed)

    def test_ascii_render_is_monochrome_black_background(self):
        config = self._ascii_config()
        source = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (36, 1))

        rendered = np.asarray(
            main.render_ascii_frame(
                source, config, ImageFont.load_default(), ascii_columns=40
            )
        )

        self.assertEqual(rendered.shape, (180, 320, 3))
        self.assertTrue(np.array_equal(rendered[:, :, 0], rendered[:, :, 1]))
        self.assertTrue(np.array_equal(rendered[:, :, 1], rendered[:, :, 2]))
        self.assertEqual(int(rendered.min()), 0)
        self.assertGreater(int(rendered.max()), 0)

    def test_ascii_render_keeps_letterbox_bars_black(self):
        data = copy.deepcopy(main.DEFAULT_CONFIG_DATA)
        data.update({"output_width": 320, "output_height": 240})
        config = main.validate_config_data(data)
        source = np.full((36, 64), 255, dtype=np.uint8)

        rendered = np.asarray(
            main.render_ascii_frame(
                source, config, ImageFont.load_default(), ascii_columns=40
            )
        )

        self.assertTrue(np.all(rendered[:30] == 0))
        self.assertTrue(np.all(rendered[210:] == 0))
        self.assertGreater(int(rendered[30:210].max()), 0)

    def test_ascii_render_ignores_custom_level_texts(self):
        first_data = copy.deepcopy(main.DEFAULT_CONFIG_DATA)
        first_data.update({"output_width": 320, "output_height": 180})
        second_data = copy.deepcopy(first_data)
        second_data["levels"] = main.generate_palette_entries(
            5, ["甲", "乙", "丙", "丁", "戊"]
        )
        source = np.tile(np.arange(64, dtype=np.uint8) * 4, (36, 1))
        font = ImageFont.load_default()

        first = np.asarray(
            main.render_ascii_frame(
                source,
                main.validate_config_data(first_data),
                font,
                ascii_columns=40,
            )
        )
        second = np.asarray(
            main.render_ascii_frame(
                source,
                main.validate_config_data(second_data),
                font,
                ascii_columns=40,
            )
        )

        np.testing.assert_array_equal(first, second)

    def test_invalid_ascii_resolution_fails_before_video_lookup(self):
        config = self._ascii_config()
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = Path(temporary_directory) / "config.json"

            with self.assertRaises(main.ConfigurationError):
                main.process_video(config, config_path, ascii_columns=39)

    def test_cli_reports_ascii_range_without_needing_input_video(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = Path(temporary_directory) / "config.json"
            main.save_config(config_path, copy.deepcopy(main.DEFAULT_CONFIG_DATA))
            stderr = io.StringIO()

            with redirect_stderr(stderr):
                result = main.main(
                    ["--config", str(config_path), "--ascii", "39"]
                )

        self.assertEqual(result, 1)
        self.assertIn("40 到 240", stderr.getvalue())


class VideoSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import cv2
        except ImportError:
            cls.cv2 = None
        else:
            cls.cv2 = cv2

    def _write_source_video(self, path: Path) -> None:
        source_writer = self.cv2.VideoWriter(
            str(path),
            self.cv2.VideoWriter_fourcc(*"mp4v"),
            12.0,
            (32, 18),
        )
        if not source_writer.isOpened():
            self.skipTest("The mp4v encoder is unavailable")
        for value in (0, 128, 255):
            source_writer.write(np.full((18, 32, 3), value, dtype=np.uint8))
        source_writer.release()

    def _write_color_source_video(self, path: Path) -> None:
        source_writer = self.cv2.VideoWriter(
            str(path),
            self.cv2.VideoWriter_fourcc(*"mp4v"),
            12.0,
            (32, 18),
        )
        if not source_writer.isOpened():
            self.skipTest("The mp4v encoder is unavailable")
        source_writer.write(
            np.full((18, 32, 3), (255, 0, 0), dtype=np.uint8)
        )
        source_writer.write(
            np.full((18, 32, 3), (0, 0, 255), dtype=np.uint8)
        )
        source_writer.release()

    def _small_video_config(self, input_path: Path, output_path: Path):
        data = copy.deepcopy(main.DEFAULT_CONFIG_DATA)
        data.update(
            {
                "input_video_path": input_path.name,
                "output_video_path": output_path.name,
                "output_width": 64,
                "output_height": 36,
                "target_columns": 8,
                "font_size": 8,
                "levels": main.generate_palette_entries(5, ["", "", "", "", ""]),
            }
        )
        return data

    def test_processes_a_small_synthetic_video_without_workspace_files(self):
        if self.cv2 is None:
            self.skipTest("OpenCV is not installed")

        cv2 = self.cv2
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory) / "中文路径"
            temporary_path.mkdir()
            input_path = temporary_path / "输入.mp4"
            output_path = temporary_path / "输出.mp4"
            self._write_source_video(input_path)

            data = self._small_video_config(input_path, output_path)
            config_path = temporary_path / "config.json"
            config = main.save_config(config_path, data)

            result_path = main.process_video(
                config,
                config_path,
                print_function=lambda _message: None,
            )

            self.assertEqual(result_path, output_path)
            self.assertTrue(output_path.is_file())
            capture = cv2.VideoCapture(str(output_path))
            self.assertTrue(capture.isOpened())
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), 64)
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)), 36)
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 3)
            self.assertAlmostEqual(capture.get(cv2.CAP_PROP_FPS), 12.0, places=1)
            capture.release()
            self.assertEqual(list(temporary_path.glob(".video-render-*")), [])

    def test_processes_a_small_ascii_video(self):
        if self.cv2 is None:
            self.skipTest("OpenCV is not installed")

        cv2 = self.cv2
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory) / "ASCII中文路径"
            temporary_path.mkdir()
            input_path = temporary_path / "输入.mp4"
            output_path = temporary_path / "ASCII输出.mp4"
            self._write_source_video(input_path)

            data = self._small_video_config(input_path, output_path)
            data.update({"output_width": 320, "output_height": 180})
            config_path = temporary_path / "config.json"
            config = main.save_config(config_path, data)

            result_path = main.process_video(
                config,
                config_path,
                ascii_columns=40,
                print_function=lambda _message: None,
            )

            self.assertEqual(result_path, output_path)
            capture = cv2.VideoCapture(str(output_path))
            self.assertTrue(capture.isOpened())
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), 320)
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)), 180)
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 3)
            has_dark_frame, dark_frame = capture.read()
            has_middle_frame, middle_frame = capture.read()
            self.assertTrue(has_dark_frame)
            self.assertTrue(has_middle_frame)
            self.assertLess(float(dark_frame.mean()), 5.0)
            self.assertGreater(int(middle_frame.max()), 100)
            black_pixel_ratio = np.mean(np.all(middle_frame < 20, axis=2))
            self.assertGreater(float(black_pixel_ratio), 0.5)
            mean_channel_difference = np.mean(
                np.abs(middle_frame[:, :, 0].astype(int) - middle_frame[:, :, 1].astype(int))
                + np.abs(middle_frame[:, :, 1].astype(int) - middle_frame[:, :, 2].astype(int))
            )
            self.assertLess(float(mean_channel_difference), 5.0)
            capture.release()
            self.assertEqual(list(temporary_path.glob(".video-render-*")), [])

    def test_ascii_dispatch_uses_opencv_bgr_grayscale_order(self):
        if self.cv2 is None:
            self.skipTest("OpenCV is not installed")

        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory) / "BGR顺序"
            temporary_path.mkdir()
            input_path = temporary_path / "彩色输入.mp4"
            output_path = temporary_path / "ASCII输出.mp4"
            self._write_color_source_video(input_path)
            data = self._small_video_config(input_path, output_path)
            data.update({"output_width": 320, "output_height": 180})
            config_path = temporary_path / "config.json"
            config = main.save_config(config_path, data)
            captured_luminance: list[float] = []

            def capture_ascii_frame(gray_frame, render_config, _font, _columns):
                captured_luminance.append(float(np.mean(gray_frame)))
                return Image.new(
                    "RGB",
                    (render_config.output_width, render_config.output_height),
                    "black",
                )

            with mock.patch.object(
                main, "render_ascii_frame", side_effect=capture_ascii_frame
            ), mock.patch.object(
                main,
                "render_grayscale_frame",
                side_effect=AssertionError("text-block renderer must not run"),
            ):
                main.process_video(
                    config,
                    config_path,
                    ascii_columns=40,
                    print_function=lambda _message: None,
                )

            self.assertEqual(len(captured_luminance), 2)
            self.assertLess(captured_luminance[0], captured_luminance[1])
            self.assertEqual(list(temporary_path.glob(".video-render-*")), [])

    def test_existing_output_is_not_overwritten_without_permission(self):
        if self.cv2 is None:
            self.skipTest("OpenCV is not installed")

        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory)
            input_path = temporary_path / "input.mp4"
            output_path = temporary_path / "output.mp4"
            input_path.write_bytes(b"input placeholder")
            output_path.write_bytes(b"user output")
            config_path = temporary_path / "config.json"
            config = main.save_config(
                config_path, self._small_video_config(input_path, output_path)
            )

            with self.assertRaises(FileExistsError):
                main.process_video(
                    config, config_path, print_function=lambda _message: None
                )

            self.assertEqual(output_path.read_bytes(), b"user output")
            self.assertEqual(list(temporary_path.glob(".video-render-*")), [])

    def test_render_failure_removes_temp_file_and_preserves_old_output(self):
        if self.cv2 is None:
            self.skipTest("OpenCV is not installed")

        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory) / "失败清理"
            temporary_path.mkdir()
            input_path = temporary_path / "输入.mp4"
            output_path = temporary_path / "已有输出.mp4"
            self._write_source_video(input_path)
            output_path.write_bytes(b"existing user video")
            config_path = temporary_path / "config.json"
            config = main.save_config(
                config_path, self._small_video_config(input_path, output_path)
            )

            with mock.patch.object(
                main, "render_grayscale_frame", side_effect=RuntimeError("render failed")
            ):
                with self.assertRaisesRegex(RuntimeError, "render failed"):
                    main.process_video(
                        config,
                        config_path,
                        overwrite=True,
                        print_function=lambda _message: None,
                    )

            self.assertEqual(output_path.read_bytes(), b"existing user video")
            self.assertEqual(list(temporary_path.glob(".video-render-*")), [])

    def test_ascii_render_failure_removes_temp_and_preserves_old_output(self):
        if self.cv2 is None:
            self.skipTest("OpenCV is not installed")

        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory) / "ASCII失败清理"
            temporary_path.mkdir()
            input_path = temporary_path / "输入.mp4"
            output_path = temporary_path / "已有输出.mp4"
            self._write_source_video(input_path)
            output_path.write_bytes(b"existing user video")
            data = self._small_video_config(input_path, output_path)
            data.update({"output_width": 320, "output_height": 180})
            config_path = temporary_path / "config.json"
            config = main.save_config(config_path, data)

            with mock.patch.object(
                main, "render_ascii_frame", side_effect=RuntimeError("ASCII failed")
            ):
                with self.assertRaisesRegex(RuntimeError, "ASCII failed"):
                    main.process_video(
                        config,
                        config_path,
                        overwrite=True,
                        ascii_columns=40,
                        print_function=lambda _message: None,
                    )

            self.assertEqual(output_path.read_bytes(), b"existing user video")
            self.assertEqual(list(temporary_path.glob(".video-render-*")), [])


if __name__ == "__main__":
    unittest.main()

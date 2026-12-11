import unittest
from pathlib import Path

from dfq.cli import build_parser, run_convert, run_evaluate, run_qat


class CliTest(unittest.TestCase):
    def test_stage_reads_config_and_overrides(self) -> None:
        parser = build_parser()
        arguments = parser.parse_args(["qat", "qat.toml", "train.epochs=1", "quant.bits=4"])
        self.assertEqual(arguments.config, Path("qat.toml"))
        self.assertEqual(arguments.overrides, ["train.epochs=1", "quant.bits=4"])
        self.assertIs(arguments.run, run_qat)

    def test_evaluate_takes_output(self) -> None:
        parser = build_parser()
        arguments = parser.parse_args(["evaluate", "e.toml", "--output", "stats.json"])
        self.assertEqual(arguments.output, Path("stats.json"))
        self.assertIs(arguments.run, run_evaluate)

    def test_convert_takes_two_paths(self) -> None:
        parser = build_parser()
        arguments = parser.parse_args(["convert", "--yolov5", "yolov5s.pt", "out.pt"])
        self.assertEqual((arguments.source, arguments.target), (Path("yolov5s.pt"), Path("out.pt")))
        self.assertTrue(arguments.yolov5)
        self.assertIs(arguments.run, run_convert)

    def test_command_is_required(self) -> None:
        parser = build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args([])


if __name__ == "__main__":
    unittest.main()

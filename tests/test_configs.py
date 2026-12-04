"""Every config file in configs/ must load into its record."""

import unittest
from pathlib import Path

from pydantic import BaseModel, ValidationError

from dfq.common.config import load_config
from dfq.recipes.configs import (
    EvaluateConfig,
    GenerateConfig,
    LabelsConfig,
    PsaqConfig,
    PtqConfig,
    QatConfig,
)

CONFIGS = Path(__file__).resolve().parent.parent / "configs"


def record_type(path: Path) -> type[BaseModel]:
    if path.parent.name == "labels":
        return LabelsConfig
    if path.stem == "psaq":
        return PsaqConfig
    prefixes: dict[str, type[BaseModel]] = {
        "generate": GenerateConfig,
        "qat": QatConfig,
        "ptq": PtqConfig,
        "evaluate": EvaluateConfig,
    }
    return next(kind for prefix, kind in prefixes.items() if path.stem.startswith(prefix))


class ConfigFilesTest(unittest.TestCase):
    def test_all_configs_load(self) -> None:
        paths = sorted(CONFIGS.rglob("*.toml"))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(path=path.name):
                load_config(path, record_type(path), [])


class MethodChecksTest(unittest.TestCase):
    def test_qat_refuses_minmax_and_ptq_needs_it(self) -> None:
        with self.assertRaises(ValidationError):
            load_config(CONFIGS / "swin_t/qat_ours.toml", QatConfig, ['quant.method="minmax"'])
        with self.assertRaises(ValidationError):
            load_config(CONFIGS / "swin_t/ptq.toml", PtqConfig, ['quant.method="lsq"'])

    def test_released_needs_quant_and_excludes_checkpoint(self) -> None:
        evaluate = CONFIGS / "yolo11s/evaluate.toml"
        quant = 'quant={method="lsq",weight_bits=4,activation_bits=8}'
        released = 'released="yolo11s-dfq-lsqw4a8"'
        config = load_config(evaluate, EvaluateConfig, [quant, released])
        self.assertEqual(config.released, "yolo11s-dfq-lsqw4a8")
        with self.assertRaises(ValidationError):
            load_config(evaluate, EvaluateConfig, [released])
        with self.assertRaises(ValidationError):
            load_config(evaluate, EvaluateConfig, [quant, released, 'checkpoint="a.pt"'])


if __name__ == "__main__":
    unittest.main()

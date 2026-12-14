"""Versioned serving bundle: the frozen CatBoost, its train-fitted preprocessor, the per-hotel
Platt calibrator and metadata, which the scoring service loads as one unit.

``bundle.json`` lists the SHA-256 of every file. ``ModelBundle.load`` refuses a bundle whose files
differ from it, whose features break the contract or whose calibrator does not cover the hotels
of the model. Files are CatBoost ``.cbm`` and JSON, never pickle. ``make bundle``
(``release.py``) writes the bundle of the model frozen by stage 2.
"""

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hotel_cancellation.audit import MAIN_HORIZON
from hotel_cancellation.baselines import K
from hotel_cancellation.data import file_sha256
from hotel_cancellation.models import CatBoostModel, PlattCalibrator

BUNDLE_DIR = Path("bundles/catboost-v1")
FORMAT_VERSION = 1
MODEL_FILES = ("catboost.cbm", "preprocessor.json")
FILES = (*MODEL_FILES, "calibrator.json")
# Risk groups of the calibrated probability (section 4.1 of the design doc):
# high: about three times the mean daily loss rate in the lists (4.4-4.8%), the level of the
# Lift@20 >= 3 criterion; medium: the break-even p* = c / (u * V) = 3 / (0.2 * 313) of section 1.2,
# above which a contact pays off for every assumed contact cost.
RISK_HIGH = 0.14
RISK_MEDIUM = 0.048


class BundleError(RuntimeError):
    """The bundle is missing, altered or inconsistent; the service must not start with it."""


def default_policy() -> dict[str, Any]:
    """H, K and risk-group thresholds frozen together with the model."""
    return {
        "horizon_days": MAIN_HORIZON,
        "k": K,
        "risk_groups": {"high": RISK_HIGH, "medium": RISK_MEDIUM},
    }


@dataclass(frozen=True)
class ModelBundle:
    path: Path
    model: CatBoostModel
    calibrator: PlattCalibrator
    metadata: dict[str, Any]

    @property
    def version(self) -> str:
        return str(self.metadata["version"])

    @property
    def hotels(self) -> tuple[str, ...]:
        return tuple(sorted(self.calibrator.coefficients))

    @property
    def horizon_days(self) -> int:
        return int(self.metadata["policy"]["horizon_days"])

    @property
    def k(self) -> int:
        return int(self.metadata["policy"]["k"])

    @property
    def risk_thresholds(self) -> tuple[float, float]:
        groups = self.metadata["policy"]["risk_groups"]
        return float(groups["high"]), float(groups["medium"])

    @classmethod
    def load(cls, path: Path) -> "ModelBundle":
        """Load and verify a bundle; any mismatch raises ``BundleError``."""
        manifest = path / "bundle.json"
        if not manifest.is_file():
            msg = f"{manifest} not found: set MODEL_BUNDLE or run `make bundle`"
            raise BundleError(msg)
        metadata = json.loads(manifest.read_text(encoding="utf-8"))
        if metadata.get("format_version") != FORMAT_VERSION:
            msg = f"{manifest}: unsupported bundle format {metadata.get('format_version')}"
            raise BundleError(msg)
        for name in FILES:
            file = path / name
            if not file.is_file() or file_sha256(file) != metadata["files"].get(name):
                msg = f"{file} differs from {manifest}: the bundle is not the released one"
                raise BundleError(msg)
        model = CatBoostModel.load(path)
        features = list(model.preprocessor.features)
        if features != metadata["features"] or list(model.booster.feature_names_) != features:
            msg = f"{path}: model features differ from {manifest}"
            raise BundleError(msg)
        calibrator = PlattCalibrator.from_dict(
            json.loads((path / "calibrator.json").read_text(encoding="utf-8"))
        )
        hotels = set(model.preprocessor.vocabulary.get("hotel", ()))
        if set(calibrator.coefficients) != hotels:
            msg = f"{path}: calibrated hotels {sorted(calibrator.coefficients)} != {sorted(hotels)}"
            raise BundleError(msg)
        bundle = cls(path, model, calibrator, metadata)
        high, medium = bundle.risk_thresholds
        if bundle.horizon_days != MAIN_HORIZON or not 0 < medium < high < 1 or bundle.k < 1:
            msg = f"{manifest}: the policy is inconsistent with the model: {metadata['policy']}"
            raise BundleError(msg)
        return bundle


def write_bundle(
    folder: Path,
    calibrator: PlattCalibrator,
    metadata: dict[str, Any],
    model: CatBoostModel | None = None,
    source: Path | None = None,
) -> ModelBundle:
    """Write a new bundle and load it back.

    Model files are saved from ``model`` or copied byte for byte from ``source``, a folder with
    ``catboost.cbm`` and ``preprocessor.json`` such as ``models/``.
    """
    if (model is None) == (source is None):
        msg = "Pass either a fitted model or a folder with its files"
        raise ValueError(msg)
    folder.mkdir(parents=True)
    if model is not None:
        model.save(folder)
    elif source is not None:
        for name in MODEL_FILES:
            shutil.copyfile(source / name, folder / name)
    (folder / "calibrator.json").write_text(
        json.dumps(calibrator.to_dict(), indent=2) + "\n", encoding="utf-8"
    )
    content = {
        "format_version": FORMAT_VERSION,
        **metadata,
        "files": {name: file_sha256(folder / name) for name in FILES},
    }
    (folder / "bundle.json").write_text(
        json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return ModelBundle.load(folder)

"""Stage 2 models: B2 logistic regression, CatBoost and per-hotel Platt calibration.

Both models share the train-fitted ``Preprocessor``. B2 drops ``lead_time``: on a snapshot it
equals days to arrival plus days since booking. Artifacts are stored as CatBoost ``.cbm`` and
JSON, never pickle.
"""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from hotel_cancellation.features import CALENDAR, Preprocessor

FloatArray = npt.NDArray[np.float64]
SEED = 42
B2_C_GRID = (0.1, 1.0, 10.0)
B2_MAX_ITER = 2000
LINEAR_EXCLUDED = ("lead_time",)
LOG_NUMERIC = ("days_since_booking", "previous_bookings_not_canceled", "previous_cancellations")
CATBOOST_GRID: tuple[dict[str, float], ...] = tuple(
    {"depth": depth, "learning_rate": rate, "l2_leaf_reg": l2}
    for depth in (4, 6, 8)
    for rate in (0.03, 0.1)
    for l2 in (1.0, 3.0, 10.0)
)
MAX_ITERATIONS = 3000
EARLY_STOPPING_ROUNDS = 200
# Early stopping uses the area under the PR curve on valid-tune, not Logloss: Logloss on a later
# window mixes ranking quality with the shift of the base rate (7.8% in train, 7.1% in tune),
# and probabilities are recalibrated on valid-calibration anyway.
CATBOOST_FIXED: dict[str, Any] = {
    "loss_function": "Logloss",
    "eval_metric": "PRAUC",
    "boost_from_average": True,
    "random_seed": SEED,
    "allow_writing_files": False,
    "verbose": 0,
}


class StopAfter:
    """CatBoost callback that stops training after a fixed number of trees.

    CatBoost builds the first trees differently for a different ``iterations`` value, so a refit
    with a fixed size keeps ``iterations=MAX_ITERATIONS`` and stops here: it reproduces the first
    trees of the early-stopped model exactly, while ``iterations=trees`` would not.
    """

    def __init__(self, trees: int) -> None:
        self.trees = trees

    def after_iteration(self, info: Any) -> bool:
        return bool(info.iteration < self.trees)


def sigmoid(raw: FloatArray) -> FloatArray:
    return np.asarray(1.0 / (1.0 + np.exp(-raw)), dtype=np.float64)


def logit(probability: FloatArray) -> FloatArray:
    clipped = np.clip(probability, 1e-6, 1 - 1e-6)
    return np.asarray(np.log(clipped / (1 - clipped)), dtype=np.float64)


def prediction_fingerprint(raw: FloatArray) -> str:
    """Hash of rounded predictions: the .cbm file itself differs between identical refits."""
    return hashlib.sha256(np.round(raw, 6).tobytes()).hexdigest()


def linear_features(features: Sequence[str]) -> tuple[str, ...]:
    return tuple(name for name in features if name not in LINEAR_EXCLUDED)


def _linear_inputs(inputs: pd.DataFrame) -> pd.DataFrame:
    """Calendar values enter B2 as categories: seasonality is not linear in the month number."""
    calendar = [name for name in CALENDAR if name in inputs]
    return inputs.astype(dict.fromkeys(calendar, str))


def _b2_pipeline(preprocessor: Preprocessor, c: float) -> Any:
    """One-hot categories; train medians, missing flags and scaling for numbers; L2 logit."""
    categorical = [
        name
        for name in preprocessor.features
        if name in preprocessor.vocabulary or name in CALENDAR
    ]
    logged = [name for name in preprocessor.features if name in LOG_NUMERIC]
    numeric = [name for name in preprocessor.features if name not in {*categorical, *logged}]
    columns = ColumnTransformer(
        [
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
            (
                "logged",
                make_pipeline(
                    FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                    SimpleImputer(strategy="median", add_indicator=True),
                    StandardScaler(),
                ),
                logged,
            ),
            (
                "numeric",
                make_pipeline(
                    SimpleImputer(strategy="median", add_indicator=True), StandardScaler()
                ),
                numeric,
            ),
        ]
    )
    return make_pipeline(columns, LogisticRegression(C=c, max_iter=B2_MAX_ITER))


def fit_b2_pipeline(
    train: pd.DataFrame, features: Sequence[str], c: float
) -> tuple[Preprocessor, Any]:
    preprocessor = Preprocessor.fit(train, linear_features(features))
    pipeline = _b2_pipeline(preprocessor, c)
    pipeline.fit(_linear_inputs(preprocessor.transform(train)), train["label"].to_numpy())
    return preprocessor, pipeline


def export_linear(pipeline: Any) -> dict[str, Any]:
    """Coefficients of a fitted B2 pipeline as plain numbers, so B2 is stored without pickle.

    One-hot weight per category; for a number: log1p flag, train median, scaler mean and scale,
    weight, and the same for its missing-value flag if train had missing values.
    """
    columns, logistic = pipeline[0], pipeline[-1]
    coefficients = logistic.coef_[0]
    terms: dict[str, Any] = {
        "intercept": float(logistic.intercept_[0]),
        "categorical": {},
        "numeric": [],
    }
    for name, transformer, fields in columns.transformers_:
        if name == "remainder" or len(fields) == 0:
            continue
        weights = coefficients[columns.output_indices_[name]]
        if name == "categorical":
            offset = 0
            for field, categories in zip(fields, transformer.categories_, strict=True):
                block = weights[offset : offset + len(categories)]
                terms["categorical"][field] = {
                    str(category): float(weight)
                    for category, weight in zip(categories, block, strict=True)
                }
                offset += len(categories)
            continue
        imputer = transformer.named_steps["simpleimputer"]
        scaler = transformer.named_steps["standardscaler"]
        flagged = [int(i) for i in imputer.indicator_.features_]
        for i, field in enumerate(fields):
            item: dict[str, Any] = {
                "name": field,
                "log": name == "logged",
                "median": float(imputer.statistics_[i]),
                "mean": float(scaler.mean_[i]),
                "scale": float(scaler.scale_[i]),
                "weight": float(weights[i]),
                "missing": None,
            }
            if i in flagged:
                j = len(fields) + flagged.index(i)
                item["missing"] = {
                    "mean": float(scaler.mean_[j]),
                    "scale": float(scaler.scale_[j]),
                    "weight": float(weights[j]),
                }
            terms["numeric"].append(item)
    return terms


def linear_raw(terms: dict[str, Any], inputs: pd.DataFrame) -> FloatArray:
    """Log-odds from exported terms; an unseen category adds nothing, as in the encoder."""
    total = np.full(len(inputs), float(terms["intercept"]))
    for field, weights in terms["categorical"].items():
        total += inputs[field].astype(str).map(weights).fillna(0.0).to_numpy(dtype=np.float64)
    for item in terms["numeric"]:
        values = inputs[item["name"]].to_numpy(dtype=np.float64)
        if item["log"]:
            values = np.log1p(values)
        missing = np.isnan(values)
        values = np.where(missing, item["median"], values)
        total += item["weight"] * (values - item["mean"]) / item["scale"]
        if item["missing"] is not None:
            flag = item["missing"]
            total += flag["weight"] * (missing - flag["mean"]) / flag["scale"]
    return total


@dataclass
class B2Model:
    """Logistic regression on the allowed features without ``lead_time``.

    Scoring uses the exported coefficients, so the evaluated and the stored model coincide.
    """

    preprocessor: Preprocessor
    terms: dict[str, Any]
    c: float
    n_iter: int

    @classmethod
    def fit(cls, train: pd.DataFrame, features: Sequence[str], c: float) -> "B2Model":
        preprocessor, pipeline = fit_b2_pipeline(train, features, c)
        return cls(preprocessor, export_linear(pipeline), c, int(pipeline[-1].n_iter_[0]))

    def raw(self, frame: pd.DataFrame) -> FloatArray:
        """Log-odds of a loss."""
        return linear_raw(self.terms, _linear_inputs(self.preprocessor.transform(frame)))

    def coefficients(self) -> pd.DataFrame:
        """Weights in log-odds: per category, and per one standard deviation of a number."""
        rows = [
            {"feature": field, "value": category, "weight": weight}
            for field, weights in self.terms["categorical"].items()
            for category, weight in weights.items()
        ]
        for item in self.terms["numeric"]:
            name = f"log1p({item['name']})" if item["log"] else item["name"]
            rows.append({"feature": name, "value": "+1 std", "weight": item["weight"]})
            if item["missing"] is not None:
                rows.append(
                    {
                        "feature": item["name"],
                        "value": "пропуск",
                        "weight": item["missing"]["weight"],
                    }
                )
        table = pd.DataFrame(rows)
        order = table["weight"].abs().sort_values(ascending=False, kind="mergesort").index
        return table.reindex(order).reset_index(drop=True)

    def save(self, folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "b2.json"
        data = {
            "c": self.c,
            "n_iter": self.n_iter,
            "preprocessor": self.preprocessor.to_dict(),
            "terms": self.terms,
        }
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, folder: Path) -> "B2Model":
        data = json.loads((folder / "b2.json").read_text(encoding="utf-8"))
        preprocessor = Preprocessor.from_dict(data["preprocessor"])
        return cls(preprocessor, data["terms"], float(data["c"]), int(data["n_iter"]))


@dataclass
class CatBoostModel:
    """CatBoost on the allowed features; categories are passed as strings."""

    preprocessor: Preprocessor
    booster: Any
    params: dict[str, float]

    @classmethod
    def fit(
        cls,
        train: pd.DataFrame,
        features: Sequence[str],
        params: dict[str, float],
        tune: pd.DataFrame | None = None,
        trees: int | None = None,
        thread_count: int = -1,
        seed: int = SEED,
    ) -> "CatBoostModel":
        """Fit on ``train``: early-stopped on ``tune``, or exactly ``trees`` trees of the same
        ``MAX_ITERATIONS`` schedule, so both give the same model on the same data and seed."""
        preprocessor = Preprocessor.fit(train, features)
        booster = CatBoostClassifier(
            iterations=MAX_ITERATIONS,
            thread_count=thread_count,
            **(CATBOOST_FIXED | {"random_seed": seed}),
            **params,
        )
        model = cls(preprocessor, booster, dict(params))
        if tune is None:
            callbacks = [StopAfter(trees)] if trees is not None else None
            booster.fit(model.pool(train, labelled=True), callbacks=callbacks)
        else:
            booster.set_params(od_type="Iter", od_wait=EARLY_STOPPING_ROUNDS, use_best_model=True)
            booster.fit(model.pool(train, labelled=True), eval_set=model.pool(tune, labelled=True))
        return model

    def pool(self, frame: pd.DataFrame, labelled: bool = False) -> Any:
        label = frame["label"].to_numpy() if labelled else None
        return Pool(
            self.preprocessor.transform(frame), label, cat_features=self.preprocessor.categorical
        )

    def raw(self, frame: pd.DataFrame, thread_count: int = -1) -> FloatArray:
        """Log-odds of a loss."""
        prediction = self.booster.predict(
            self.pool(frame), prediction_type="RawFormulaVal", thread_count=thread_count
        )
        return np.asarray(prediction, dtype=np.float64)

    @property
    def iterations(self) -> int:
        return int(self.booster.tree_count_)

    def save(self, folder: Path) -> list[Path]:
        folder.mkdir(parents=True, exist_ok=True)
        model_path, preprocessor_path = folder / "catboost.cbm", folder / "preprocessor.json"
        self.booster.save_model(str(model_path), format="cbm")
        preprocessor_path.write_text(
            json.dumps(self.preprocessor.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return [model_path, preprocessor_path]

    @classmethod
    def load(cls, folder: Path) -> "CatBoostModel":
        booster = CatBoostClassifier()
        booster.load_model(str(folder / "catboost.cbm"), format="cbm")
        data = json.loads((folder / "preprocessor.json").read_text(encoding="utf-8"))
        params = {
            name: float(value)
            for name, value in booster.get_params().items()
            if name in ("depth", "learning_rate", "l2_leaf_reg")
        }
        return cls(Preprocessor.from_dict(data), booster, params)


@dataclass(frozen=True)
class PlattCalibrator:
    """Per-hotel Platt scaling ``p = sigmoid(slope * raw + intercept)`` fitted on one window.

    The mapping is monotone inside a hotel, so rankings, AP and ROC-AUC per hotel do not change.
    """

    coefficients: dict[str, tuple[float, float]]

    @classmethod
    def fit(cls, raw: FloatArray, label: FloatArray, hotel: pd.Series) -> "PlattCalibrator":
        hotels = hotel.to_numpy()
        coefficients = {}
        for name in sorted(set(hotels)):
            mask = hotels == name
            model = LogisticRegression(C=np.inf).fit(raw[mask].reshape(-1, 1), label[mask])
            coefficients[str(name)] = (float(model.coef_[0, 0]), float(model.intercept_[0]))
        return cls(coefficients)

    def predict(self, raw: FloatArray, hotel: pd.Series) -> FloatArray:
        slope = hotel.map({name: value[0] for name, value in self.coefficients.items()})
        intercept = hotel.map({name: value[1] for name, value in self.coefficients.items()})
        if slope.isna().any():
            msg = "The calibrator was not fitted for some hotels"
            raise ValueError(msg)
        return sigmoid(slope.to_numpy(dtype=np.float64) * raw + intercept.to_numpy(np.float64))

    def to_dict(self) -> dict[str, dict[str, float]]:
        return {
            name: {"slope": slope, "intercept": intercept}
            for name, (slope, intercept) in self.coefficients.items()
        }

    @classmethod
    def from_dict(cls, data: dict[str, dict[str, float]]) -> "PlattCalibrator":
        return cls(
            {name: (float(item["slope"]), float(item["intercept"])) for name, item in data.items()}
        )

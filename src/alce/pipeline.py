"""Stage-by-stage pipeline CLI (PROJECT_PLAN §10.3): `python -m alce.pipeline <stage>` or `alce`.

Data layout under paths.data:
  manifests/manifest.parquet              inference store: no GT counts
  targets/ground_truth.parquet            target store: GT boxes (offline only)
  targets/targets.parquet                 operation / quality / cost targets
  yolo_dataset/                           detector_train + detector_val only
  predictions/<split>/part-*.parquet      frozen pre-labels
  features/<split>/part-*.parquet
  jev/jev_cache.jsonl
Models under paths.models (estimator/<variant>/, fusion/<variant>/, policy/locked_policy.json),
reports under paths.experiments.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as parquet
import typer

from alce.configuration import (
    current_environment,
    environment_paths,
    list_configuration_names,
    load_configuration,
    read_environment_file,
    resolve_path,
)
from alce.data.schema import (
    ESTIMATOR_SPLITS,
    GROUND_TRUTH_SCHEMA,
    MANIFEST_SCHEMA,
    SPLIT_NAMES,
)

app = typer.Typer(help="ALCE pipeline: BDD100K pre-label quality, cost and routing.")


@app.callback()
def load_secrets_from_environment_file() -> None:
    """Every command sees TYPESAFE_API_KEY, HF_TOKEN and the CVAT settings of `.env`."""
    read_environment_file()


config_app = typer.Typer(help="Inspect configuration.")
app.add_typer(config_app, name="config")

ShardOption = Annotated[str, typer.Option(help="i/N: process the i-th of N slices of images")]
DeviceOption = Annotated[str, typer.Option(help="cuda device index, 'cpu' or 'cuda'")]
SendImageOption = Annotated[
    bool | None, typer.Option(help="send the image overlay to Jev (default: configs/jev.yaml)")
]
IncludeBaseScoresOption = Annotated[
    bool | None, typer.Option(help="show Jev the base estimate (default: configs/jev.yaml)")
]


# --- helpers -------------------------------------------------------------------------------------


def data_path(*parts: str) -> Path:
    return resolve_path("data").joinpath(*parts)


def model_path(*parts: str) -> Path:
    return resolve_path("models").joinpath(*parts)


def experiment_path(*parts: str) -> Path:
    return resolve_path("experiments").joinpath(*parts)


def read_table(path: Path) -> pd.DataFrame:
    if not Path(path).exists():
        raise typer.BadParameter(f"{path} is missing: run the earlier stage first")
    return parquet.read_table(path).to_pandas()


def write_table(frame: pd.DataFrame, path: Path, schema: pa.Schema | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(frame, schema=schema, preserve_index=False)
    temporary = path.with_suffix(".tmp")
    parquet.write_table(table, temporary)
    temporary.replace(path)


def write_json(value, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, default=_json_default), encoding="utf-8")


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def parse_shard(shard: str) -> tuple[int, int]:
    index, count = (int(value) for value in shard.split("/"))
    if not 1 <= index <= count:
        raise typer.BadParameter("shard must be i/N with 1 <= i <= N")
    return index, count


def shard_rows(frame: pd.DataFrame, shard: str) -> pd.DataFrame:
    index, count = parse_shard(shard)
    frame = frame.sort_values("image_id").reset_index(drop=True)
    return frame.iloc[index - 1 :: count]


def parse_splits(value: str) -> list[str]:
    names = [name.strip() for name in value.split(",") if name.strip()]
    unknown = set(names) - set(SPLIT_NAMES)
    if unknown:
        raise typer.BadParameter(f"unknown splits {sorted(unknown)}; expected {SPLIT_NAMES}")
    return names


def load_manifest() -> pd.DataFrame:
    """Manifest with image paths moved to this environment's BDD image folders."""
    from alce.data.prepare import relocate_image_paths

    manifest = read_table(data_path("manifests", "manifest.parquet"))
    directories = {
        official_split: resolve_path(f"bdd_images_{official_split}")
        for official_split in manifest["official_split"].unique()
    }
    return relocate_image_paths(manifest, directories)


def load_predictions(split_name: str) -> pd.DataFrame:
    from alce.detectors.infer import read_parts

    return read_parts(data_path("predictions", split_name))


def aligned(features: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """Rows of `other` in the order of features.image_id (1:1, all present)."""
    indexed = other.set_index("image_id")
    missing = set(features["image_id"]) - set(indexed.index)
    if missing:
        raise ValueError(f"{len(missing)} images lack rows, e.g. {sorted(missing)[:3]}")
    return indexed.loc[features["image_id"]].reset_index()


def stop(message: str) -> None:
    typer.echo(message, err=True)
    raise typer.Exit(1)


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def compute_log_path() -> Path:
    return experiment_path("compute_log.jsonl")


def read_compute_log() -> list[dict]:
    path = compute_log_path()
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def log_compute(command: str, started_at: str, seconds: float, status: str) -> None:
    """One line per command run: wall time is part of the reported compute cost."""
    entry = {
        "command": command,
        "started_at": started_at,
        "seconds": round(seconds, 3),
        "status": status,
        "environment": current_environment(),
    }
    try:
        path = compute_log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(entry) + "\n")
    except OSError:
        pass  # logging must never break a stage


def timed(command: str, function):
    """Wrap a command so its wall time and outcome go to compute_log.jsonl."""
    import functools
    import time

    @functools.wraps(function)
    def wrapper(*arguments, **keyword_arguments):
        started_at, start = now(), time.perf_counter()
        status = "error"
        try:
            result = function(*arguments, **keyword_arguments)
            status = "ok"
            return result
        except typer.Exit as exit_signal:
            status = "ok" if exit_signal.exit_code == 0 else "stopped"
            raise
        finally:
            log_compute(command, started_at, time.perf_counter() - start, status)

    return wrapper


# --- config --------------------------------------------------------------------------------------


@config_app.command("list")
def config_list() -> None:
    for name in list_configuration_names():
        typer.echo(name)


@config_app.command("show")
def config_show(name: str) -> None:
    typer.echo(json.dumps(load_configuration(name), indent=1, ensure_ascii=False))


@config_app.command("paths")
def config_paths() -> None:
    typer.echo(f"ALCE_ENV={current_environment()}")
    for key in environment_paths():
        path = resolve_path(key)
        typer.echo(f"{key:<20} {'ok ' if path.exists() else '-- '} {path}")


# --- 1. data -------------------------------------------------------------------------------------


@app.command()
def prepare(
    worker_count: int = 8,
    official_splits: Annotated[str, typer.Option(help="train,val")] = "train,val",
) -> None:
    """Inventory images + labels, clean GT, group / stratify and assign leakage-safe splits."""
    from alce.data.bdd_labels import load_bdd_labels
    from alce.data.prepare import build_manifest_and_ground_truth, ground_truth_count_per_image
    from alce.data.splits import (
        SplitParameters,
        assign_splits,
        split_assignment_sha256,
        summarize_splits,
    )

    names = [name.strip() for name in official_splits.split(",")]
    images = {name: load_bdd_labels(resolve_path(f"bdd_labels_{name}")) for name in names}
    directories = {name: resolve_path(f"bdd_images_{name}") for name in names}
    manifest, ground_truth, report = build_manifest_and_ground_truth(
        images, directories, worker_count=worker_count, show_progress=True
    )
    typer.echo(report.summary())
    allowed_missing = float(
        load_configuration("dataset").get("maximum_missing_image_fraction", 0.01)
    )
    if report.missing_fraction() > allowed_missing:
        stop(
            f"{report.missing_fraction():.1%} of labelled images have no file (allowed "
            f"{allowed_missing:.1%}): check the bdd_images_* folders before splitting"
        )
    parameters = SplitParameters.from_configuration()
    manifest = assign_splits(
        manifest, ground_truth_count_per_image(manifest, ground_truth).tolist(), parameters
    )
    checksum = split_assignment_sha256(manifest)
    if parameters.expected_split_sha256 and checksum != parameters.expected_split_sha256:
        stop(
            f"split sha256 {checksum} != frozen {parameters.expected_split_sha256} in "
            "configs/dataset.yaml: data or settings changed"
        )
    manifest = manifest[MANIFEST_SCHEMA.names]
    write_table(manifest, data_path("manifests", "manifest.parquet"), MANIFEST_SCHEMA)
    write_table(ground_truth, data_path("targets", "ground_truth.parquet"), GROUND_TRUTH_SCHEMA)
    summary = summarize_splits(manifest)
    data_path("manifests", "preparation_report.txt").write_text(
        report.summary() + "\n" + summary + "\n", encoding="utf-8"
    )
    typer.echo(summary)
    if not parameters.expected_split_sha256:
        typer.echo(f"freeze it: set splits.expected_split_sha256: {checksum} in dataset.yaml")


# --- 2. detector ---------------------------------------------------------------------------------


@app.command("export-yolo-dataset")
def export_yolo_dataset_command() -> None:
    """YOLO-format images/labels for detector_train / detector_val only."""
    from alce.detectors.train import export_yolo_dataset

    data_file = export_yolo_dataset(
        load_manifest(),
        read_table(data_path("targets", "ground_truth.parquet")),
        data_path("yolo_dataset"),
    )
    typer.echo(f"wrote {data_file}")


@app.command("train-detector")
def train_detector_command(
    device: DeviceOption = "0",
    resume_from: Annotated[Path | None, typer.Option(help="last.pt of an earlier run")] = None,
    time_limit_hours: Annotated[float | None, typer.Option(help="stop before this")] = None,
) -> None:
    """Fine-tune YOLO26s on detector_train; best checkpoint chosen on detector_val."""
    from alce.detectors.infer import verify_weight_checksum
    from alce.detectors.train import DetectorTrainingSettings, train_detector

    configuration = load_configuration("detector")
    pretrained = resolve_path("pretrained_weights") / configuration["pretrained_file"]
    verify_weight_checksum(pretrained, configuration["pretrained_sha256"])
    best = train_detector(
        pretrained,
        data_path("yolo_dataset", "data.yaml"),
        resolve_path("models"),
        DetectorTrainingSettings.from_configuration(),
        device=device,
        resume_from=resume_from,
        time_limit_hours=time_limit_hours,
    )
    typer.echo(f"best checkpoint: {best}")


@app.command("evaluate-detector")
def evaluate_detector_command(device: DeviceOption = "0") -> None:
    """detector_val mAP / recall per class and per candidate confidence threshold."""
    from alce.detectors.infer import detector_version_of
    from alce.detectors.train import evaluate_detector

    configuration = load_configuration("detector")
    weights = resolve_path("detector_weights")
    report = evaluate_detector(
        weights,
        data_path("yolo_dataset", "data.yaml"),
        configuration["confidence_thresholds_to_compare"],
        int(configuration["predict"]["image_size"]),
        device=device,
    )
    output = experiment_path("detector", detector_version_of(weights))
    output.mkdir(parents=True, exist_ok=True)
    report.to_csv(output / "detector_validation.csv", index=False)
    typer.echo(report.to_string(index=False))


@app.command("predict-detector")
def predict_detector_command(
    splits: str = ",".join(ESTIMATOR_SPLITS),
    shard: ShardOption = "1/1",
    device: DeviceOption = "0",
) -> None:
    """Frozen pre-labels for the estimator splits (resumable parts)."""
    from alce.detectors.infer import PredictionSettings, run_detector

    manifest = load_manifest()
    settings = PredictionSettings.from_configuration()
    shard_index, shard_count = parse_shard(shard)
    for split_name in parse_splits(splits):
        rows = shard_rows(manifest[manifest["split"] == split_name], shard)
        run_detector(
            resolve_path("detector_weights"),
            [Path(path) for path in rows["path"]],
            settings,
            data_path("predictions", split_name),
            device=device,
            part_prefix=f"shard{shard_index}of{shard_count}",
            show_progress=True,
        )
        typer.echo(f"{split_name}: {len(rows)} images predicted")


# --- 3. targets ----------------------------------------------------------------------------------


@app.command("build-targets")
def build_targets_command(
    splits: str = ",".join(ESTIMATOR_SPLITS),
    minimum_iou: Annotated[float | None, typer.Option(help="sensitivity override")] = None,
    keep_iou: Annotated[float | None, typer.Option(help="sensitivity override")] = None,
    profile: Annotated[str | None, typer.Option(help="cost profile name")] = None,
    bad_definition: Annotated[
        str | None, typer.Option(help="any | severe; default from matching.yaml")
    ] = None,
    output_name: str = "targets.parquet",
) -> None:
    """Hungarian matching + taxonomy + quality + simulated costs for each image."""
    from dataclasses import replace

    from alce.data.schema import TARGETS_SCHEMA
    from alce.detectors.infer import prelabels_only
    from alce.matching.taxonomy import MatchingParameters, SevereErrorParameters
    from alce.simulator.cost import load_cost_profile
    from alce.simulator.targets import build_targets_table

    parameters = MatchingParameters.from_configuration()
    if minimum_iou is not None:
        parameters = replace(parameters, minimum_iou=minimum_iou)
    if keep_iou is not None:
        parameters = replace(parameters, keep_iou=keep_iou)
    severe_parameters = SevereErrorParameters.from_configuration()
    if bad_definition is not None:
        severe_parameters = replace(severe_parameters, bad_definition=bad_definition)
    cost_profile = load_cost_profile(profile)
    manifest = load_manifest()
    ground_truth = read_table(data_path("targets", "ground_truth.parquet"))
    tables = []
    for split_name in parse_splits(splits):
        image_ids = sorted(manifest.loc[manifest["split"] == split_name, "image_id"])
        predictions = prelabels_only(load_predictions(split_name))
        missing = set(image_ids) - set(predictions["image_id"])
        # images without any stored box simply have no rows: P is empty there
        tables.append(
            build_targets_table(
                image_ids, predictions, ground_truth, parameters, cost_profile, severe_parameters
            )
        )
        typer.echo(f"{split_name}: {len(image_ids)} images ({len(missing)} with no pre-label)")
    table = pa.concat_tables(tables)
    write_table(table.to_pandas(), data_path("targets", output_name), TARGETS_SCHEMA)
    frame = table.to_pandas()
    typer.echo(
        frame[["n_add", "n_delete", "n_resize", "n_relabel", "n_severe", "quality"]]
        .describe()
        .T.to_string()
    )
    typer.echo(
        f"bad ({severe_parameters.bad_definition}): {frame['bad'].mean():.1%} of images; "
        f"any error: {frame['bad_any'].mean():.1%}; "
        f"missed pedestrian / rider that matters: {frame['critical_miss'].mean():.1%}"
    )
    typer.echo("oracle routes: " + frame["oracle_route"].value_counts().to_json())


# --- 4. features ---------------------------------------------------------------------------------


@app.command("extract-features")
def extract_features_command(
    splits: str = ",".join(ESTIMATOR_SPLITS),
    shard: ShardOption = "1/1",
    with_dinov3: bool = True,
    device: DeviceOption = "cuda",
) -> None:
    """Handcrafted + DINOv3 global (+ dense) features, resumable parts."""
    from alce.features.extract import extract_features

    detector = load_configuration("detector")["predict"]
    dataset = load_configuration("dataset")
    dinov3_configuration = load_configuration("dinov3")
    runner, cache_key, batch_size = None, "", 16
    if with_dinov3:
        from alce.features.dinov3 import DinoRunner, DinoSettings

        settings = DinoSettings.from_configuration()
        runner = DinoRunner(settings, device=device)
        cache_key, batch_size = settings.cache_key, settings.batch_size
    manifest = load_manifest()
    shard_index, shard_count = parse_shard(shard)
    for split_name in parse_splits(splits):
        rows = shard_rows(manifest[manifest["split"] == split_name], shard)
        extract_features(
            rows,
            load_predictions(split_name),
            float(detector["prelabel_confidence_threshold"]),
            data_path("features", split_name, f"shard{shard_index}of{shard_count}"),
            rows_per_part=int(dinov3_configuration["rows_per_part"]),
            include_metadata=bool(dataset["use_metadata_features"]),
            dinov3_runner=runner,
            dinov3_cache_key=cache_key,
            dinov3_batch_size=batch_size,
            with_dense=bool(dinov3_configuration["dense"]["enabled"]),
            context_ring_patches=int(dinov3_configuration["dense"]["context_ring_patches"]),
            show_progress=True,
        )
        typer.echo(f"{split_name}: features for {len(rows)} images")


def load_split_features(split_name: str) -> pd.DataFrame:
    from alce.features.extract import read_features

    directory = data_path("features", split_name)
    shard_directories = sorted(path for path in directory.glob("shard*") if path.is_dir())
    frames = [read_features(path) for path in shard_directories] or [read_features(directory)]
    frame = pd.concat(frames, ignore_index=True).sort_values("image_id").reset_index(drop=True)
    if frame["image_id"].duplicated().any():
        raise ValueError(f"duplicated images across feature shards of {split_name}")
    return frame


# --- 5. estimators -------------------------------------------------------------------------------


def estimator_inputs(split_name: str, manifest: pd.DataFrame, targets: pd.DataFrame):
    features = load_split_features(split_name)
    expected = set(manifest.loc[manifest["split"] == split_name, "image_id"])
    if set(features["image_id"]) != expected:
        raise ValueError(f"features of {split_name} do not cover exactly its images")
    return features, aligned(features, targets), aligned(features, manifest)


def variant_settings(variant: str) -> tuple[str, tuple[str, ...]]:
    variants = load_configuration("estimator")["variants"]
    if variant not in variants:
        raise typer.BadParameter(f"unknown variant {variant}; have {sorted(variants)}")
    return variants[variant]["kind"], tuple(variants[variant]["feature_groups"])


@app.command("train-estimator")
def train_estimator_command(
    variants: Annotated[str, typer.Option(help="comma list; default all")] = "",
) -> None:
    """Fit on estimator_train (5-fold OOF + final model, early stopping on estimator_val);
    store frozen predictions for estimator_val, calibration and final_test."""
    from alce.data.splits import assert_no_leak
    from alce.estimators.base import LightGBMSettings
    from alce.estimators.estimator import ImageEstimator, out_of_fold_predictions
    from alce.evaluation.metrics import classification_metrics, regression_metrics
    from alce.simulator.cost import load_cost_profile

    settings = LightGBMSettings.from_configuration()
    profile = load_cost_profile()
    manifest = load_manifest()
    targets = read_table(data_path("targets", "targets.parquet"))
    train_features, train_targets, train_manifest = estimator_inputs(
        "estimator_train", manifest, targets
    )
    assert_no_leak(
        train_features["image_id"],
        manifest,
        forbidden_splits=("detector_train", "detector_val", "calibration", "final_test"),
    )
    val_features, val_targets, _ = estimator_inputs("estimator_val", manifest, targets)
    names = [name for name in variants.split(",") if name] or list(
        load_configuration("estimator")["variants"]
    )
    for variant in names:
        kind, groups = variant_settings(variant)
        available = {name.split("__", 1)[0] for name in train_features.columns}
        if not set(groups) <= available:
            typer.echo(f"skip {variant}: missing feature groups {sorted(set(groups) - available)}")
            continue
        typer.echo(f"{variant}: out-of-fold predictions ({settings.fold_count} folds)")
        out_of_fold = out_of_fold_predictions(
            kind, groups, settings, profile, train_features, train_targets,
            train_manifest["group_id"],
        )  # fmt: skip
        estimator = ImageEstimator(kind, groups, settings, profile).fit(
            train_features, train_targets, train_manifest["group_id"], val_features, val_targets
        )
        out_of_fold_targets = aligned(out_of_fold, train_targets)
        estimator.calibrate_bad_probability(out_of_fold["p_bad_raw"], out_of_fold_targets["bad"])
        estimator.calibrate_critical_miss_probability(
            out_of_fold["p_critical_miss_raw"], out_of_fold_targets["critical_miss"]
        )
        estimator.feature_version = str(train_features["feature_version"].iloc[0])
        directory = model_path("estimator", variant)
        estimator.save(directory / "estimator.pkl")
        write_table(out_of_fold, directory / "out_of_fold_estimator_train.parquet")
        for split_name in ("estimator_val", "calibration", "final_test"):
            features = load_split_features(split_name)
            write_table(
                estimator.predict(features), directory / f"predictions_{split_name}.parquet"
            )
        validation = aligned(read_table(directory / "predictions_estimator_val.parquet"), targets)
        predicted = read_table(directory / "predictions_estimator_val.parquet")
        metrics = {
            "proxy_corr": regression_metrics(
                validation["proxy_corr"], predicted["cost_correction"]
            ),
            "proxy_manual": regression_metrics(
                validation["proxy_manual"], predicted["cost_manual"]
            ),
            "quality": regression_metrics(validation["quality"], predicted["quality"]),
            "bad": classification_metrics(validation["bad"], predicted["p_bad"]),
            "critical_miss": classification_metrics(
                validation["critical_miss"], predicted["p_critical_miss"]
            ),
        }
        if kind == "operation":
            for name in ("add", "delete", "resize", "relabel"):
                metrics[f"n_{name}"] = regression_metrics(
                    validation[f"n_{name}"], predicted[f"expected_{name}"]
                )
        write_json(
            {"variant": variant, "kind": kind, "groups": groups, "estimator_val": metrics},
            directory / "metrics.json",
        )
        typer.echo(json.dumps(metrics, indent=1, default=_json_default))


# --- 6. Jev and fusion ---------------------------------------------------------------------------


def development_subset(
    manifest_rows: pd.DataFrame, out_of_fold: pd.DataFrame, count: int, seed: int
) -> list[str]:
    """Fixed before looking at any test result: stratified by time of day x predicted
    uncertainty tertile (OOF interval width), so easy and hard images are both present."""
    frame = manifest_rows[["image_id", "time_of_day"]].merge(
        out_of_fold[["image_id", "delta_low_raw", "delta_high_raw"]], on="image_id"
    )
    width = frame["delta_high_raw"] - frame["delta_low_raw"]
    frame["uncertainty"] = pd.qcut(width.rank(method="first"), 3, labels=False)
    frame["stratum"] = frame["time_of_day"] + "|" + frame["uncertainty"].astype(str)
    random_generator = np.random.default_rng(seed)
    share = min(1.0, count / len(frame))
    chosen = []
    for _, members in frame.sort_values("image_id").groupby("stratum"):
        take = int(round(share * len(members)))
        chosen += list(random_generator.choice(members["image_id"], size=take, replace=False))
    return sorted(chosen)[:count]


@app.command("collect-jev")
def collect_jev_command(
    split: str = "estimator_train",
    variant: str = "",
    selection: Annotated[str, typer.Option(help="development | gate | all")] = "development",
    limit: Annotated[int | None, typer.Option(help="call at most this many images")] = None,
    send_image: SendImageOption = None,
    include_base_scores: IncludeBaseScoresOption = None,
) -> None:
    """Call Jev on a fixed image selection; judgments cached in jev_cache.jsonl."""
    from dataclasses import replace as replace_fields

    from alce.detectors.infer import prelabels_only
    from alce.judges.cache import JudgmentCache
    from alce.judges.jev_adapter import JevClient, JevSettings

    variant = variant or load_configuration("estimator")["proposed_variant"]
    manifest = load_manifest()
    rows = manifest[manifest["split"] == split]
    directory = model_path("estimator", variant)
    if selection == "development":
        if split != "estimator_train":
            raise typer.BadParameter("development selection is drawn from estimator_train")
        fusion = load_configuration("estimator")["fusion"]
        out_of_fold = read_table(directory / "out_of_fold_estimator_train.parquet")
        image_ids = development_subset(
            rows, out_of_fold, int(fusion["development_image_count"]),
            int(load_configuration("estimator")["seed"]),
        )  # fmt: skip
    elif selection == "gate":
        from alce.routing.gate import RuleGate

        locked = json.loads(model_path("policy", "locked_policy.json").read_text("utf-8"))
        estimates = read_table(directory / f"predictions_{split}.parquet")
        mask = RuleGate(**locked["gate"]).select(estimates)
        image_ids = sorted(estimates.loc[mask, "image_id"])
    elif selection == "all":
        image_ids = sorted(rows["image_id"])
    else:
        raise typer.BadParameter("selection must be development, gate or all")
    if limit is not None:
        image_ids = image_ids[:limit]
    base = read_table(
        directory
        / (
            "out_of_fold_estimator_train.parquet"
            if split == "estimator_train"
            else f"predictions_{split}.parquet"
        )
    ).set_index("image_id")
    predictions = prelabels_only(load_predictions(split))
    boxes_by_image = dict(tuple(predictions.groupby("image_id", sort=False)))
    send, include, setting_name = jev_setting(send_image, include_base_scores)
    settings = replace_fields(
        JevSettings.from_configuration(), send_image=send, include_base_scores=include
    )
    typer.echo(f"Jev setting {setting_name}: {len(image_ids)} images")
    client = JevClient(settings, JudgmentCache(data_path("jev", "jev_cache.jsonl")))
    by_image = rows.set_index("image_id")
    status_counts: dict[str, int] = {}
    for position, image_id in enumerate(image_ids, start=1):
        boxes = boxes_by_image.get(image_id, predictions.iloc[0:0])
        base_scores = {
            "quality": round(float(base.at[image_id, "quality"]), 3),
            "p_bad": round(float(base.at[image_id, "p_bad"]), 3),
        }
        record = client.evaluate(
            image_id,
            Path(by_image.at[image_id, "path"]),
            by_image.at[image_id, "sha256"],
            boxes[["x1", "y1", "x2", "y2"]].to_numpy().tolist(),
            boxes["class_id"].tolist(),
            boxes["confidence"].tolist(),
            base_scores,
        )
        status_counts[record["status"]] = status_counts.get(record["status"], 0) + 1
        if position % 50 == 0 or position == len(image_ids):
            typer.echo(f"{position}/{len(image_ids)} {status_counts}")


def jev_setting(
    send_image: bool | None = None, include_base_scores: bool | None = None
) -> tuple[bool, bool, str]:
    """(send_image, include_base_scores, setting name); unset flags come from configs/jev.yaml."""
    from alce.judges.cache import jev_setting_name

    configuration = load_configuration("jev")
    send = bool(configuration["send_image"]) if send_image is None else send_image
    include = (
        bool(configuration["include_base_scores"])
        if include_base_scores is None
        else include_base_scores
    )
    return send, include, jev_setting_name(send, include)


def jev_flags_of(setting_name: str | None) -> tuple[bool | None, bool | None]:
    """Inverse of jev_setting_name; None = the configured setting."""
    if setting_name is None:
        return None, None
    input_kind, scores = setting_name.split("_")
    return input_kind == "image", scores == "scores"


def fusion_directory(variant: str, setting_name: str | None = None) -> Path:
    """The configured Jev setting drives the system; other settings are ablations."""
    default_name = jev_setting()[2]
    if setting_name is None or setting_name == default_name:
        return model_path("fusion", variant)
    return model_path("fusion", variant, "ablations", setting_name)


def jev_records() -> list[dict]:
    from alce.judges.cache import read_records

    return read_records(data_path("jev", "jev_cache.jsonl"))


def load_judgments(
    image_ids, send_image: bool | None = None, include_base_scores: bool | None = None
) -> pd.DataFrame:
    """Latest successful judgment per image for one Jev input setting (any image otherwise
    gets status 'missing')."""
    from alce.judges.cache import latest_judgments_by_image
    from alce.judges.questions import JUDGMENT_FIELDS

    send, include, _ = jev_setting(send_image, include_base_scores)
    model = load_configuration("jev")["model"]
    records = latest_judgments_by_image(jev_records(), model, send, include)
    rows = []
    for image_id in image_ids:
        record = records.get(image_id, {"status": "missing", "normalized_judgments": {}})
        judgments = record.get("normalized_judgments") or {}
        rows.append(
            {
                "image_id": image_id,
                "status": record["status"],
                **{name: judgments.get(name) for name in JUDGMENT_FIELDS},
            }
        )
    return pd.DataFrame(rows)


@app.command("train-fusion")
def train_fusion_command(
    variant: str = "",
    send_image: SendImageOption = None,
    include_base_scores: IncludeBaseScoresOption = None,
) -> None:
    """Fusion of base OOF outputs + Jev judgments on the development subset; frozen fused
    predictions for every image of val / calibration / test that has a successful judgment."""
    from alce.estimators.base import LightGBMSettings
    from alce.estimators.estimator import ImageEstimator
    from alce.estimators.fusion import fusion_input
    from alce.simulator.cost import load_cost_profile

    variant = variant or load_configuration("estimator")["proposed_variant"]
    fusion_settings = load_configuration("estimator")["fusion"]
    _, groups = variant_settings(variant)
    manifest = load_manifest()
    targets = read_table(data_path("targets", "targets.parquet"))
    features = load_split_features("estimator_train")
    out_of_fold = read_table(
        model_path("estimator", variant, "out_of_fold_estimator_train.parquet")
    )
    send, include, setting_name = jev_setting(send_image, include_base_scores)
    judgments = load_judgments(features["image_id"], send, include)
    frame = fusion_input(features, out_of_fold, judgments)
    if len(frame) < int(fusion_settings["minimum_successful_judgments"]):
        stop(f"only {len(frame)} successful judgments: fusion not trained (base system stands)")
    frame_targets = aligned(frame, targets)
    group_ids = aligned(frame, manifest)["group_id"]
    fusion = ImageEstimator(
        "operation", (*groups, "base", "jev"), LightGBMSettings.from_configuration(),
        load_cost_profile(),
    ).fit(frame, frame_targets, group_ids)  # fmt: skip
    directory = fusion_directory(variant, setting_name)
    fusion.save(directory / "fusion.pkl")
    for split_name in ("estimator_val", "calibration", "final_test"):
        split_features = load_split_features(split_name)
        base = read_table(model_path("estimator", variant, f"predictions_{split_name}.parquet"))
        split_judgments = load_judgments(split_features["image_id"], send, include)
        split_frame = fusion_input(split_features, base, split_judgments)
        fused = fusion.predict(split_frame) if len(split_frame) else pd.DataFrame()
        write_table(fused, directory / f"fused_{split_name}.parquet")
        typer.echo(f"{split_name}: fused {len(fused)} images")
    typer.echo(f"fusion ({setting_name}) trained on {len(frame)} development images")


# --- 7. gate, policy, calibration ----------------------------------------------------------------


def combined_estimates(
    variant: str, split_name: str, gate=None, setting_name: str | None = None
) -> pd.DataFrame:
    """Base estimates, fused where the gate selects an image and its Jev call succeeded."""
    from alce.routing.decide import final_estimates

    base = read_table(model_path("estimator", variant, f"predictions_{split_name}.parquet"))
    fused_path = fusion_directory(variant, setting_name) / f"fused_{split_name}.parquet"
    if gate is None or not fused_path.exists():
        return final_estimates(base, np.zeros(len(base), dtype=bool))
    send, include = jev_flags_of(setting_name)
    judgments = load_judgments(base["image_id"], send, include).set_index("image_id")["status"]
    called = gate.select(base)
    fused = read_table(fused_path)
    return final_estimates(base, called, judgments, fused if len(fused) else None)


@app.command("tune-gate")
def tune_gate_command(variant: str = "", split: str = "estimator_val") -> None:
    """Choose policy thresholds (and the gate call rate when fusion exists) on validation by
    total simulated cost under the quality constraint; lock them in locked_policy.json."""
    from itertools import product

    from alce.estimators.estimator import ImageEstimator
    from alce.evaluation.metrics import policy_outcome
    from alce.evaluation.policy_replay import meets_quality_constraint
    from alce.routing.gate import RuleGate
    from alce.routing.policy import RoutingPolicy, optional_limit

    if split != "estimator_val":
        raise typer.BadParameter("the gate and thresholds are tuned on estimator_val only")
    variant = variant or load_configuration("estimator")["proposed_variant"]
    routing = load_configuration("routing")
    tuning, accept = routing["tuning"], routing["accept"]
    estimator = ImageEstimator.load(model_path("estimator", variant, "estimator.pkl"))
    ood_policy = estimator.preprocessor.ood_threshold(float(accept["ood_quantile"]))
    ood_gate = estimator.preprocessor.ood_threshold(float(routing["gate"]["ood_quantile"]))
    targets = read_table(data_path("targets", "targets.parquet"))
    has_fusion = model_path("fusion", variant, f"fused_{split}.parquet").exists()
    call_rates = tuning["maximum_call_rate_grid"] if has_fusion else [0.0]
    limit, level = float(accept["false_acceptance_rate_limit"]), float(accept["confidence_level"])
    base_policy = RoutingPolicy.from_configuration(ood_threshold=ood_policy)
    best = None
    for call_rate in call_rates:
        gate = RuleGate.from_configuration(ood_threshold=ood_gate)
        gate = RuleGate(**{**gate.to_dict(), "maximum_call_rate": float(call_rate)})
        estimates = combined_estimates(variant, split, gate if has_fusion else None)
        split_targets = aligned(estimates, targets)
        call_cost = float(tuning["call_cost_seconds"]) * estimates["called_jev"].sum()
        for quality_minimum, bad_maximum, operations_maximum, margin in product(
            tuning["quality_minimum_grid"],
            tuning["bad_probability_maximum_grid"],
            tuning["expected_operations_maximum_grid"],
            tuning["correction_margin_grid"],
        ):
            policy = base_policy.with_changes(
                quality_minimum=float(quality_minimum),
                bad_probability_maximum=float(bad_maximum),
                expected_operations_maximum=optional_limit(operations_maximum),
                correction_margin=float(margin),
            )
            routes = policy.decide(estimates)["route"].to_numpy(object)
            if not meets_quality_constraint(routes, split_targets, limit, level):
                continue
            total = policy_outcome(routes, split_targets)["total_cost"] + call_cost
            if best is None or total < best["total_cost"]:
                best = {
                    "total_cost": total,
                    "policy": policy.to_dict(),
                    "gate": gate.to_dict(),
                    "fusion_enabled": has_fusion,
                    "call_rate": float(estimates["called_jev"].mean()),
                }
    if best is None:
        stop("no setting meets the quality constraint on validation")
    locked = {"variant": variant, "locked_at": now(), "tuned_on": split, **best}
    write_json(locked, model_path("policy", "locked_policy.json"))
    typer.echo(json.dumps(locked, indent=1, default=_json_default))


@app.command()
def calibrate(variant: str = "", split: str = "calibration") -> None:
    """After locking: CQR interval of Delta on the calibration split, and the one-sided false
    acceptance bound of the locked policy; ACCEPT is switched off if the bound is too high."""
    from alce.estimators.estimator import ImageEstimator
    from alce.estimators.uncertainty import fit_conformal_interval
    from alce.routing.gate import RuleGate
    from alce.routing.policy import RoutingPolicy, accept_risk_check

    if split != "calibration":
        raise typer.BadParameter("calibration uses the calibration split only")
    locked_path = model_path("policy", "locked_policy.json")
    locked = json.loads(locked_path.read_text(encoding="utf-8"))
    variant = variant or locked["variant"]
    targets = read_table(data_path("targets", "targets.parquet"))
    estimator_path = model_path("estimator", variant, "estimator.pkl")
    estimator = ImageEstimator.load(estimator_path)
    base = read_table(model_path("estimator", variant, f"predictions_{split}.parquet"))
    observed = aligned(base, targets)["proxy_delta"]
    coverage = estimator.settings.interval_coverage
    estimator.delta_interval = fit_conformal_interval(
        base["delta_low_raw"], base["delta_high_raw"], observed, coverage
    )
    estimator.save(estimator_path)
    # refresh stored predictions so they carry the calibrated interval
    for split_name in ("estimator_val", "calibration", "final_test"):
        write_table(
            estimator.predict(load_split_features(split_name)),
            model_path("estimator", variant, f"predictions_{split_name}.parquet"),
        )
    accept = load_configuration("routing")["accept"]
    policy = RoutingPolicy(**locked["policy"])  # tuned thresholds, ACCEPT not yet restricted

    def check_rows(estimates: pd.DataFrame, rows: np.ndarray) -> dict:
        routes = policy.decide(estimates[rows].reset_index(drop=True))["route"]
        return accept_risk_check(
            routes,
            aligned(estimates[rows], targets)["bad"],
            float(accept["false_acceptance_rate_limit"]),
            float(accept["confidence_level"]),
            int(accept["minimum_accepted_for_bound"]),
        ) | {"image_count": int(rows.sum())}

    # base model on every image: what the API and every failed / skipped Jev call use
    base_estimates = combined_estimates(variant, split, None)
    checks = {"base": check_rows(base_estimates, np.ones(len(base_estimates), dtype=bool))}
    if locked.get("fusion_enabled"):
        # fused estimates only where the gate called Jev and the call succeeded
        estimates = combined_estimates(variant, split, RuleGate(**locked["gate"]))
        fused = estimates["fused"].to_numpy(bool)
        checks["fused"] = check_rows(estimates, fused) | {
            "called_count": int(estimates["called_jev"].sum()),
            "jev_status_counts": estimates.loc[estimates["called_jev"], "jev_status"]
            .value_counts()
            .to_dict(),
        }
    else:
        checks["fused"] = {"accept_kept": False, "reason": "fusion not enabled"}
    locked["accept_checks"] = checks
    locked.pop("accept_check", None)
    locked["delta_interval"] = estimator.delta_interval.to_dict()
    locked["calibrated_at"] = now()
    write_json(locked, locked_path)
    typer.echo(json.dumps({"delta_interval": locked["delta_interval"], **checks}, indent=1))


# --- 8. evaluation -------------------------------------------------------------------------------


@app.command()
def evaluate(split: str = "final_test", resamples: int = 2000) -> None:
    """Run the locked protocol once on the test split: baselines, estimators, Jev, oracle."""
    from alce.data.schema import ROUTE_ACCEPT, ROUTE_CORRECTION, ROUTE_MANUAL
    from alce.estimators.uncertainty import interval_coverage_and_width
    from alce.evaluation.bootstrap import (
        paired_bootstrap_mean_difference,
        paired_bootstrap_saving_percent,
    )
    from alce.evaluation.metrics import (
        classification_metrics,
        correction_manual_regret_by_predicted_gap,
        per_image_route_costs,
        regression_metrics,
        subgroup_table,
    )
    from alce.evaluation.policy_replay import (
        CountConfidenceRegression,
        add_gap_closed,
        add_savings,
        constant_routes,
        evaluate_routes,
        tune_class_calibrated_baseline,
        tune_confidence_baseline,
    )
    from alce.routing.gate import RuleGate
    from alce.routing.policy import locked_routing_policy

    locked = json.loads(model_path("policy", "locked_policy.json").read_text(encoding="utf-8"))
    accept = load_configuration("routing")["accept"]
    limit, level = float(accept["false_acceptance_rate_limit"]), float(accept["confidence_level"])
    manifest = load_manifest()
    targets = read_table(data_path("targets", "targets.parquet"))
    features = load_split_features(split)
    split_targets = aligned(features, targets)
    split_manifest = aligned(features, manifest)
    count = len(features)
    rows, routes_by_method = [], {}

    def record(name: str, routes, call_rate: float = 0.0):
        routes_by_method[name] = np.asarray(routes, dtype=object)
        rows.append(evaluate_routes(name, routes, split_targets, limit, level, call_rate))

    record("B0_always_manual", constant_routes(ROUTE_MANUAL, count))
    record("B1_always_correction", constant_routes(ROUTE_CORRECTION, count))
    record("B1a_always_accept", constant_routes(ROUTE_ACCEPT, count))
    val_features = load_split_features("estimator_val")
    val_targets = aligned(val_features, targets)
    b2 = tune_confidence_baseline(
        val_features, val_targets, [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], limit, level
    )
    record("B2_confidence_threshold", b2.routes(features))
    class_baseline = fit_class_calibrated_baseline()
    class_scores = {
        split_name: class_baseline.image_scores(
            prelabels_of(split_name), load_split_features(split_name)["image_id"]
        )
        for split_name in dict.fromkeys(("estimator_val", "calibration", split))
    }
    class_baseline = tune_class_calibrated_baseline(
        class_baseline, class_scores["estimator_val"], val_targets, limit, level
    )
    record("B2b_class_calibrated_confidence", class_baseline.routes(class_scores[split]))
    train_features = load_split_features("estimator_train")
    b3 = CountConfidenceRegression().fit(train_features, aligned(train_features, targets))
    record("B3_count_confidence_regression", b3.routes(features))

    policy = locked_routing_policy(locked)
    estimate_metrics = {}
    for variant in load_configuration("estimator")["variants"]:
        path = model_path("estimator", variant, f"predictions_{split}.parquet")
        if not path.exists():
            continue
        estimates = aligned(features, read_table(path))
        record(variant, policy.decide(estimates)["route"])
        estimate_metrics[variant] = {
            "proxy_corr": regression_metrics(
                split_targets["proxy_corr"], estimates["cost_correction"]
            ),
            "proxy_delta": regression_metrics(split_targets["proxy_delta"], estimates["delta"]),
            "quality": regression_metrics(split_targets["quality"], estimates["quality"]),
            "bad": classification_metrics(split_targets["bad"], estimates["p_bad"]),
            "critical_miss": classification_metrics(
                split_targets["critical_miss"], estimates["p_critical_miss"]
            ),
            "delta_interval": interval_coverage_and_width(
                estimates["delta_low"], estimates["delta_high"], split_targets["proxy_delta"]
            ),
        }
        if variant == locked["variant"]:
            record(
                "B1b_binary_correction_manual",
                policy.with_changes(accept_enabled=False).decide(estimates)["route"],
            )
    variant = locked["variant"]
    if locked.get("fusion_enabled"):
        judgments = load_judgments(features["image_id"])
        ok = judgments["status"].to_numpy() == "ok"
        route_columns = ["p_route_accept", "p_route_correction", "p_route_manual"]
        direct = np.where(
            ok,
            np.array([ROUTE_ACCEPT, ROUTE_CORRECTION, ROUTE_MANUAL], dtype=object)[
                np.nan_to_num(judgments[route_columns].to_numpy(np.float64), nan=-1).argmax(1)
            ],
            ROUTE_MANUAL,
        )
        record("B8_jev_direct_decision", direct, call_rate=float(ok.mean()))
        full_gate = RuleGate(**{**locked["gate"], "maximum_call_rate": 1.0})
        full = aligned(features, combined_estimates(variant, split, full_gate))
        record("B9_fusion_full_call", policy.decide(full)["route"], float(full["fused"].mean()))
        adaptive = aligned(features, combined_estimates(variant, split, RuleGate(**locked["gate"])))
        record(
            "B10_adaptive_fusion",
            policy.decide(adaptive)["route"],
            float(adaptive["called_jev"].mean()),
        )
        ablations = model_path("fusion", variant, "ablations")
        for setting_directory in sorted(ablations.glob("*")) if ablations.exists() else []:
            if not (setting_directory / f"fused_{split}.parquet").exists():
                continue
            ablated = aligned(
                features,
                combined_estimates(variant, split, full_gate, setting_directory.name),
            )
            record(
                f"B9_fusion_full_call__{setting_directory.name}",
                policy.decide(ablated)["route"],
                float(ablated["fused"].mean()),
            )
    record("B11_oracle", split_targets["oracle_route"].to_numpy(object))

    results = add_gap_closed(add_savings(pd.DataFrame(rows)))
    # CORRECTION vs MANUAL near a tie, on validation (where a margin may be chosen) and on test
    bin_edges = load_configuration("routing")["near_tie_bin_edges"]
    near_tie_tables = []
    for table_split in dict.fromkeys(("estimator_val", split)):
        table_features = features if table_split == split else load_split_features(table_split)
        table_targets = aligned(table_features, targets)
        gate = RuleGate(**locked["gate"]) if locked.get("fusion_enabled") else None
        table_estimates = aligned(table_features, combined_estimates(variant, table_split, gate))
        near_tie_tables.append(
            correction_manual_regret_by_predicted_gap(
                policy.decide(table_estimates)["route"],
                table_targets,
                table_estimates["delta"],
                bin_edges,
            ).assign(split=table_split, method=variant if gate is None else "B10_adaptive_fusion")
        )
    output = experiment_path(split)
    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / "policy_results.csv", index=False)
    near_tie = pd.concat(near_tie_tables, ignore_index=True)
    near_tie.to_csv(output / "correction_manual_near_tie.csv", index=False)
    risk_coverage = write_risk_coverage(
        locked, split, features, split_targets, targets, accept, output,
        extra_scores={
            split_name: {"B2b_class_calibrated_confidence": scores["risk"].to_numpy(np.float64)}
            for split_name, scores in class_scores.items()
        },
    )  # fmt: skip

    # primary comparison declared up front: B10 vs B7 (or the best available pair)
    comparisons = {}
    group_ids = split_manifest["group_id"]
    candidates = [("B10_adaptive_fusion", variant), (variant, "B6_dinov3_global")]
    for first, second in candidates:
        if first in routes_by_method and second in routes_by_method and first != second:
            first_costs = per_image_route_costs(routes_by_method[first], split_targets)
            second_costs = per_image_route_costs(routes_by_method[second], split_targets)
            comparisons[f"{first}_vs_{second}"] = {
                "cost_per_image_difference": paired_bootstrap_mean_difference(
                    first_costs, second_costs, group_ids, resamples
                ),
                "saving_percent_vs_second": paired_bootstrap_saving_percent(
                    first_costs, second_costs, group_ids, resamples
                ),
            }
    subgroup_frame = split_manifest[["image_id", "time_of_day", "weather", "scene"]].copy()
    subgroup_frame["density_quartile"] = pd.qcut(
        split_targets["n_gt"].rank(method="first"), 4, labels=["q1", "q2", "q3", "q4"]
    ).astype(str)
    main_method = "B10_adaptive_fusion" if "B10_adaptive_fusion" in routes_by_method else variant
    if main_method in routes_by_method:
        subgroup_frame["regret"] = per_image_route_costs(
            routes_by_method[main_method], split_targets
        ) - per_image_route_costs(split_targets["oracle_route"].to_numpy(object), split_targets)
        subgroup_table(
            subgroup_frame, "regret", ["time_of_day", "weather", "scene", "density_quartile"]
        ).to_csv(output / f"subgroups_{main_method}.csv", index=False)
    write_json(
        {
            "split": split,
            "evaluated_at": now(),
            "locked_policy": locked,
            "estimator_metrics": estimate_metrics,
            "paired_comparisons": comparisons,
            "compute": compute_summary(locked["variant"], split, features),
            "risk_coverage": risk_coverage,
            "correction_manual_near_tie": json.loads(near_tie.to_json(orient="records")),
            "disclaimer": "Simulated costs from GT-derived operations, not human annotation time",
        },
        output / "report.json",
    )
    columns = [
        "method", "cost_per_image", "saving_vs_manual_percent", "saving_vs_assisted_percent",
        "regret", "regret_accept_decisions", "regret_correction_manual_choice", "gap_closed",
        "acceptance_coverage", "false_acceptance_rate", "meets_quality_constraint", "call_rate",
    ]  # fmt: skip
    typer.echo(results[[name for name in columns if name in results]].to_string(index=False))


def prelabels_of(split_name: str) -> pd.DataFrame:
    from alce.detectors.infer import prelabels_only

    return prelabels_only(load_predictions(split_name))


def fit_class_calibrated_baseline():
    """B2b fitted on estimator_train pre-label boxes against GT (offline, like the estimator)."""
    from alce.evaluation.policy_replay import ClassCalibratedConfidenceBaseline
    from alce.matching.taxonomy import MatchingParameters, SevereErrorParameters
    from alce.simulator.targets import prediction_correctness

    boxes = prediction_correctness(
        prelabels_of("estimator_train"),
        read_table(data_path("targets", "ground_truth.parquet")),
        MatchingParameters.from_configuration(),
        SevereErrorParameters.from_configuration(),
    )
    return ClassCalibratedConfidenceBaseline.fit(boxes)


def acceptance_risk_scores(
    locked: dict, split: str, features: pd.DataFrame
) -> dict[str, np.ndarray]:
    """Per method, a risk score for every image of `split` (higher = accept later)."""
    from alce.evaluation.policy_replay import CONFIDENCE_COLUMN
    from alce.routing.gate import RuleGate

    scores = {"B2_confidence_threshold": 1.0 - features[CONFIDENCE_COLUMN].to_numpy(np.float64)}
    for variant in load_configuration("estimator")["variants"]:
        path = model_path("estimator", variant, f"predictions_{split}.parquet")
        if path.exists():
            scores[variant] = aligned(features, read_table(path))["p_bad"].to_numpy(np.float64)
    if locked.get("fusion_enabled"):
        adaptive = combined_estimates(locked["variant"], split, RuleGate(**locked["gate"]))
        scores["B10_adaptive_fusion"] = aligned(features, adaptive)["p_bad"].to_numpy(np.float64)
    return scores


def write_risk_coverage(
    locked: dict,
    split: str,
    features: pd.DataFrame,
    split_targets: pd.DataFrame,
    targets: pd.DataFrame,
    accept: dict,
    output: Path,
    extra_scores: dict[str, dict[str, np.ndarray]] | None = None,
) -> dict:
    """Risk-coverage curves on the test split and, per tolerated risk level, the coverage of a
    threshold chosen on calibration (SGR). Writes risk_coverage_curves.csv and
    risk_coverage_levels.csv; returns AURC and levels per method for report.json.
    extra_scores: per split, scores of methods fitted inside `evaluate` (row order = features)."""
    from alce.evaluation.risk_coverage import (
        area_under_risk_coverage,
        coverage_at_risk_levels,
        risk_coverage_curve,
    )

    calibration_features = load_split_features("calibration")
    calibration_bad = aligned(calibration_features, targets)["bad"].to_numpy(bool)
    calibration_scores = acceptance_risk_scores(locked, "calibration", calibration_features)
    calibration_scores.update((extra_scores or {}).get("calibration", {}))
    test_bad = split_targets["bad"].to_numpy(bool)
    test_scores = acceptance_risk_scores(locked, split, features)
    test_scores.update((extra_scores or {}).get(split, {}))
    # reference: a perfect ranking that knows the GT (not deployable)
    test_scores["B11_oracle_ranking"] = test_bad.astype(np.float64)
    curves, levels, summary = [], [], {}
    for method, score in test_scores.items():
        curves.append(risk_coverage_curve(score, test_bad).assign(method=method))
        summary[method] = {"aurc": area_under_risk_coverage(score, test_bad)}
        if method in calibration_scores:
            table = coverage_at_risk_levels(
                calibration_scores[method],
                calibration_bad,
                score,
                test_bad,
                [float(level) for level in accept["risk_coverage_levels"]],
                float(accept["confidence_level"]),
                int(accept["minimum_accepted_for_bound"]),
            ).assign(method=method)
            levels.append(table)
            summary[method]["levels"] = json.loads(table.to_json(orient="records"))
    pd.concat(curves, ignore_index=True).to_csv(output / "risk_coverage_curves.csv", index=False)
    if levels:
        pd.concat(levels, ignore_index=True).to_csv(
            output / "risk_coverage_levels.csv", index=False
        )
    return summary


def compute_summary(variant: str, split: str, features: pd.DataFrame) -> dict:
    """Compute cost of the pipeline (PROJECT_PLAN §8.2, §12): stage wall times from
    compute_log.jsonl, estimator inference time per image, Jev calls on this split."""
    import time

    from alce.estimators.estimator import ImageEstimator
    from alce.judges.cache import usage_summary

    stage_seconds: dict[str, float] = {}
    for entry in read_compute_log():
        if entry.get("status") == "ok":
            stage_seconds[entry["command"]] = stage_seconds.get(entry["command"], 0.0) + float(
                entry["seconds"]
            )
    estimator = ImageEstimator.load(model_path("estimator", variant, "estimator.pkl"))
    start = time.perf_counter()
    estimator.predict(features)
    estimator_seconds = time.perf_counter() - start
    send, include, setting_name = jev_setting()
    split_images = set(features["image_id"])
    model = load_configuration("jev")["model"]
    calls = [
        record
        for record in jev_records()
        if record["image_id"] in split_images
        and record.get("requested_model") == model
        and bool(record.get("send_image", True)) == send
        and bool(record.get("include_base_scores", True)) == include
    ]
    return {
        "stage_seconds_total": stage_seconds,
        "estimator_inference_ms_per_image": 1000 * estimator_seconds / max(len(features), 1),
        "jev": {"setting": setting_name, **usage_summary(calls)},
        "note": "stage times sum every successful run logged on this machine or copied here",
    }


@app.command()
def sensitivity(split: str = "final_test", variant: str = "") -> None:
    """Monte Carlo cost weights + density scenario for the locked operation-aware policy."""
    from alce.evaluation.sensitivity import (
        evaluate_profile,
        noisy_prelabel_profiles,
        sample_profiles,
        summarize_sensitivity,
    )
    from alce.routing.policy import locked_routing_policy
    from alce.simulator.cost import load_cost_profile, load_false_acceptance_penalty

    locked = json.loads(model_path("policy", "locked_policy.json").read_text(encoding="utf-8"))
    variant = variant or locked["variant"]
    kind, _ = variant_settings(variant)
    penalty = load_false_acceptance_penalty()
    if kind != "operation":
        raise typer.BadParameter("sensitivity re-costs expected counts: operation variants only")
    configuration = load_configuration("cost_profiles")["sensitivity"]
    estimates = read_table(model_path("estimator", variant, f"predictions_{split}.parquet"))
    targets = aligned(estimates, read_table(data_path("targets", "targets.parquet")))
    policy = locked_routing_policy(locked)
    profiles = sample_profiles(
        load_cost_profile(configuration["lower_profile"]),
        load_cost_profile(configuration["upper_profile"]),
        int(configuration["sample_count"]),
        float(configuration["correlated_fraction"]),
        int(configuration["seed"]),
    )
    rows = [
        evaluate_profile(profile, targets, estimates, policy, false_acceptance_penalty=penalty)
        | {"scenario": "monte_carlo"}
        for profile in profiles
    ]
    density = float(configuration["density_scan_seconds_per_box"])
    rows += [
        evaluate_profile(load_cost_profile(name), targets, estimates, policy, density, penalty)
        | {"scenario": "density_scan"}
        for name in load_configuration("cost_profiles")["profiles"]
    ]
    # rework-penalty sweep on the default profile (Monte Carlo rows come first for the summary)
    rows += [
        evaluate_profile(load_cost_profile(), targets, estimates, policy, 0.0, float(factor))
        | {"scenario": "false_acceptance_penalty"}
        for factor in configuration["false_acceptance_penalty_grid"]
    ]
    noisy_rows = [
        evaluate_profile(profile, targets, estimates, policy, false_acceptance_penalty=penalty)
        | {"scenario": "noisy_prelabel"}
        for profile in noisy_prelabel_profiles(
            load_cost_profile(), configuration["noisy_prelabel_scenarios"]
        )
    ]
    rows += noisy_rows
    results = pd.DataFrame(rows)
    output = experiment_path(split, "sensitivity")
    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / f"profiles_{variant}.csv", index=False)
    summary = summarize_sensitivity(results.iloc[: len(profiles)])
    noisy_columns = [
        "verify", "delete", "oracle_manual_share", "manual_share", "accept_share",
        "saving_vs_manual_percent", "saving_vs_assisted_percent", "regret_per_image",
    ]  # fmt: skip
    noisy = pd.DataFrame(noisy_rows)[noisy_columns]
    noisy.to_csv(output / f"noisy_prelabel_{variant}.csv", index=False)
    summary["noisy_prelabel"] = json.loads(noisy.to_json(orient="records"))
    write_json(summary, output / f"summary_{variant}.json")
    typer.echo(json.dumps(summary, indent=1))


# --- 9. decisions and CVAT -----------------------------------------------------------------------


@app.command()
def decide(split: str = "final_test", limit: int | None = None) -> None:
    """decisions.parquet with the locked pipeline (no GT is read)."""
    from alce.routing.decide import build_decisions, decisions_table
    from alce.routing.gate import RuleGate
    from alce.routing.policy import locked_routing_policy

    locked = json.loads(model_path("policy", "locked_policy.json").read_text(encoding="utf-8"))
    gate = RuleGate(**locked["gate"]) if locked.get("fusion_enabled") else None
    estimates = combined_estimates(locked["variant"], split, gate)
    if limit is not None:
        estimates = estimates.sort_values("image_id").head(limit)
    frame = build_decisions(
        estimates,
        locked_routing_policy(locked),
        model_version=f"{locked['variant']}@{locked['locked_at']}",
        cost_profile=load_configuration("cost_profiles")["default_profile"],
    )
    path = data_path("decisions", f"decisions_{split}.parquet")
    path.parent.mkdir(parents=True, exist_ok=True)
    parquet.write_table(decisions_table(frame), path)
    typer.echo(frame["route"].value_counts().to_string())


@app.command("export-cvat")
def export_cvat_command(
    split: str = "final_test",
    batch_id: Annotated[str, typer.Option(help="idempotency key of this batch")] = "demo",
    limit: Annotated[int | None, typer.Option(help="first N images")] = None,
    sandbox: Annotated[bool, typer.Option(help="use the SIMULATED sandbox project")] = False,
) -> None:
    """Push routed tasks to CVAT: ACCEPT keeps P, CORRECTION imports P, MANUAL is empty."""
    from alce.annotation.cvat_adapter import CvatAdapter, CvatSettings, connect_to_cvat
    from alce.annotation.formats import plan_routed_tasks, write_sidecar
    from alce.detectors.infer import prelabels_only

    settings = CvatSettings.from_configuration()
    decisions = read_table(data_path("decisions", f"decisions_{split}.parquet"))
    decisions = decisions.sort_values("image_id")
    if limit is not None:
        decisions = decisions.head(limit)
    manifest = load_manifest()
    model_version = str(decisions["model_version"].iloc[0]).replace(":", "").replace("@", "-")
    plans = plan_routed_tasks(decisions, manifest, batch_id, model_version[:40])
    prelabels = prelabels_only(load_predictions(split))
    sizes = {
        row.image_id: (int(row.width), int(row.height))
        for row in manifest[manifest["image_id"].isin(decisions["image_id"])].itertuples()
    }
    project = settings.sandbox_project_name if sandbox else settings.project_name
    with connect_to_cvat(settings.default_url) as client:
        adapter = CvatAdapter(client, settings, project_name=project)
        mappings = adapter.create_routed_tasks(plans, prelabels, sizes)
    sidecar = data_path("cvat", f"{batch_id}_mapping.json")
    write_sidecar(sidecar, mappings, decisions)
    for plan in plans:
        typer.echo(f"{plan.name}: {len(plan.image_ids)} images, pre-labels {plan.import_prelabels}")
    typer.echo(f"mapping: {sidecar}")


@app.command("cvat-round-trip")
def cvat_round_trip_command(
    split: str = "final_test",
    limit: Annotated[
        int | None, typer.Option(help="images; default smoke_test_image_count")
    ] = None,
    batch_id: str = "roundtrip",
) -> None:
    """Sandbox only: upload the GT boxes of a few images, export them back and check that
    nothing was lost, duplicated or moved (PROJECT_PLAN §9.2 round trip)."""
    from alce.annotation.cvat_adapter import CvatAdapter, CvatSettings, connect_to_cvat
    from alce.annotation.formats import (
        ROUND_TRIP_EXPORT_FORMAT,
        RoutedTaskPlan,
        compare_round_trip,
        read_cvat_export,
    )
    from alce.data.schema import BDD_CLASSES, ROUTE_CORRECTION

    settings = CvatSettings.from_configuration()
    count = limit or int(load_configuration("cvat")["smoke_test_image_count"])
    manifest = load_manifest()
    rows = manifest[manifest["split"] == split].sort_values("image_id").head(count)
    ground_truth = read_table(data_path("targets", "ground_truth.parquet"))
    ground_truth = ground_truth[ground_truth["image_id"].isin(rows["image_id"])]
    sizes = {row.image_id: (int(row.width), int(row.height)) for row in rows.itertuples()}
    plan = RoutedTaskPlan(
        name=f"alce-{batch_id}-roundtrip-ground-truth",
        route=ROUTE_CORRECTION,
        image_ids=tuple(rows["image_id"]),
        image_paths=tuple(rows["path"]),
        import_prelabels=False,
    )
    export_file = data_path("cvat", f"{batch_id}_roundtrip_export.zip")
    export_file.parent.mkdir(parents=True, exist_ok=True)
    with connect_to_cvat(settings.default_url) as client:
        adapter = CvatAdapter(client, settings, project_name=settings.sandbox_project_name)
        mappings = adapter.create_routed_tasks([plan], ground_truth.iloc[0:0], sizes)
        frame_image_ids = [
            mapping.image_id for mapping in sorted(mappings, key=lambda item: item.frame_index)
        ]
        task = adapter.find_task(plan.name)
        imported = adapter.import_predictions(
            task, frame_image_ids, ground_truth, sizes, ground_truth=True
        )
        adapter.export_annotations(plan.name, export_file, ROUND_TRIP_EXPORT_FORMAT)
    file_names = {row.image_id: Path(row.path).name for row in rows.itertuples()}
    expected = pd.DataFrame(
        {
            "file_name": ground_truth["image_id"].map(file_names),
            "class_name": [BDD_CLASSES[int(value)] for value in ground_truth["class_id"]],
            "x1": ground_truth["x1"].astype(float),
            "y1": ground_truth["y1"].astype(float),
            "x2": ground_truth["x2"].astype(float),
            "y2": ground_truth["y2"].astype(float),
        }
    )
    report = {
        "task": plan.name,
        "boxes_imported_now": imported,
        **compare_round_trip(expected, read_cvat_export(export_file)),
    }
    write_json(report, data_path("cvat", f"{batch_id}_roundtrip_report.json"))
    typer.echo(json.dumps(report, indent=1))
    if not report["passed"]:
        stop("round trip changed the boxes: see the report")


@app.command("cvat-status")
def cvat_status_command(batch_id: str = "demo", sandbox: bool = False) -> None:
    """Job stage / state of every task of a batch -> data/cvat/<batch>_status.csv."""
    from alce.annotation.cvat_adapter import CvatAdapter, CvatSettings, connect_to_cvat

    settings = CvatSettings.from_configuration()
    project = settings.sandbox_project_name if sandbox else settings.project_name
    with connect_to_cvat(settings.default_url) as client:
        adapter = CvatAdapter(client, settings, project_name=project)
        status = adapter.sync_task_status(adapter.task_names_of_batch(batch_id))
    path = data_path("cvat", f"{batch_id}_status.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    status.to_csv(path, index=False)
    typer.echo(status.to_string(index=False) if len(status) else f"no tasks for {batch_id}")


@app.command("cvat-export")
def cvat_export_command(
    batch_id: str = "demo",
    sandbox: bool = False,
    export_format: str = "CVAT for images 1.1",
) -> None:
    """Export the annotations of every task of a batch to data/cvat/exports/ (no images)."""
    from alce.annotation.cvat_adapter import CvatAdapter, CvatSettings, connect_to_cvat

    settings = CvatSettings.from_configuration()
    project = settings.sandbox_project_name if sandbox else settings.project_name
    directory = data_path("cvat", "exports")
    directory.mkdir(parents=True, exist_ok=True)
    with connect_to_cvat(settings.default_url) as client:
        adapter = CvatAdapter(client, settings, project_name=project)
        for name in adapter.task_names_of_batch(batch_id):
            output = adapter.export_annotations(name, directory / f"{name}.zip", export_format)
            typer.echo(f"{name}: {output}")


@app.command()
def serve(
    host: str = "127.0.0.1",
    port: int = 8000,
    device: Annotated[str, typer.Option(help="cpu, cuda or cuda:N")] = "cpu",
    web: Annotated[
        bool, typer.Option(help="Serve local frontend dataset and upload endpoints.")
    ] = False,
    web_cvat: Annotated[
        bool, typer.Option(help="Enable authenticated CVAT handoff via the local frontend.")
    ] = False,
    web_jev: Annotated[
        bool, typer.Option(help="Enable manual TypeSafe Jev reviews via the local frontend.")
    ] = False,
    legacy: Annotated[
        bool, typer.Option(help="Serve the historical three-route experiment.")
    ] = False,
) -> None:
    """Internal API (PROJECT_PLAN §9.3): /health, /predict, /metrics with the locked models."""
    import uvicorn

    from alce.service.api import create_app
    from alce.service.inference import InferenceEngine

    if (web or web_cvat or web_jev) and host not in ("127.0.0.1", "localhost", "::1"):
        raise typer.BadParameter("The web extensions require a loopback host.")
    uvicorn.run(
        create_app(
            lambda: InferenceEngine.from_artifacts(device=device, legacy=legacy),
            web_directory=resolve_path("data") if web or web_cvat or web_jev else None,
            cvat_enabled=web_cvat,
            jev_enabled=web_jev,
            binary=not legacy,
        ),
        host=host,
        port=port,
    )


# --- V5: object-centric error estimation (configs/v5, src/alce/object_errors) -------------------


@app.command("v5-audit")
def v5_audit() -> None:
    """P0: split hash, leakage, detector exposure, prediction / GT integrity."""
    from alce.object_errors.commands import run_audit, v5_experiment_path

    report = run_audit()
    for failure in report["failures"]:
        typer.echo(f"FAILED: {failure}", err=True)
    typer.echo(f"audit {'passed' if report['passed'] else 'FAILED'}: {v5_experiment_path()}")
    if not report["passed"]:
        raise typer.Exit(1)


@app.command("v5-build-error-supervision")
def v5_build_error_supervision(
    splits: Annotated[str, typer.Option(help="comma-separated estimator splits")] = ",".join(
        ESTIMATOR_SPLITS
    ),
    overwrite: Annotated[bool, typer.Option(help="rebuild splits already built")] = False,
) -> None:
    """P1: per pre-label / candidate / missed-object error tables (offline, reads GT)."""
    from alce.object_errors.commands import run_build

    outcomes = run_build(parse_splits(splits), overwrite)
    failed = False
    for split_name, outcome in outcomes.items():
        typer.echo(f"{split_name}: {outcome}")
        failed |= isinstance(outcome, dict) and outcome["identity_violations"] > 0
    if failed:
        stop("identity checks failed: see build_manifest.json")


@app.command("v5-diagnose")
def v5_diagnose() -> None:
    """P1: distributions, candidate coverage, workflow / oracle diagnostics (train / val only)."""
    from alce.object_errors.commands import run_diagnostics, v5_experiment_path

    run_diagnostics()
    typer.echo(f"diagnostics written to {v5_experiment_path('p1')}")


@app.command("v5-visualize")
def v5_visualize(
    count: Annotated[int, typer.Option(help="images, spread over quality quintiles")] = 20,
    seed: Annotated[int, typer.Option()] = 42,
    fetch_missing: Annotated[
        bool, typer.Option(help="download missing estimator_val images with the Kaggle CLI")
    ] = False,
) -> None:
    """P1: draw the error supervision of estimator_val images."""
    from alce.object_errors.commands import run_visualize

    written = run_visualize(count, seed, fetch_missing)
    typer.echo(f"{len(written)} pictures in {written[0].parent if written else '-'}")


@app.command("v5-pilot-fetch-images")
def v5_pilot_fetch_images() -> None:
    """P2: download the resolution-pilot images (Kaggle CLI, read-only)."""
    from alce.object_errors.commands import run_pilot_fetch_images

    typer.echo(run_pilot_fetch_images())


@app.command("v5-baselines")
def v5_baselines(
    overwrite_features: Annotated[
        bool, typer.Option(help="recompute the cached GT-free box features")
    ] = False,
) -> None:
    """P2: confidence / hand-crafted LightGBM baselines (fit train, report val)."""
    from alce.object_errors.commands import run_baselines, v5_experiment_path

    run_baselines(overwrite_features)
    typer.echo(f"baselines written to {v5_experiment_path('p2', 'baselines.json')}")


@app.command("v5-pilot-extract")
def v5_pilot_extract(
    resolutions: Annotated[
        list[str] | None, typer.Option(help="resolution names from configs/v5/pilot.yaml")
    ] = None,
) -> None:
    """P2: DINOv3 features of the pilot images at each resolution (GPU), with measurements."""
    from alce.object_errors.commands import run_pilot_extract

    for name, values in run_pilot_extract(resolutions).items():
        typer.echo(f"{name}: {values['throughput_images_per_second_end_to_end']} images/s")


@app.command("v5-pilot-evaluate")
def v5_pilot_evaluate() -> None:
    """P2: small-object metrics per resolution and the pre-declared decision (CPU)."""
    from alce.object_errors.commands import run_pilot_evaluate

    report = run_pilot_evaluate()
    typer.echo(f"chosen resolution: {report['decision']['chosen_resolution']}")


@app.command("v5-pilot-diagnose")
def v5_pilot_diagnose() -> None:
    """P2: diagnostic checks of the pilot (area budgets, spatial baselines, verification)."""
    from alce.object_errors.commands import run_pilot_diagnose, v5_experiment_path

    run_pilot_diagnose()
    typer.echo(f"written to {v5_experiment_path('p2', 'resolution_pilot_diagnostics.json')}")


@app.command("v5-prepare-feature-source")
def v5_prepare_feature_source(
    output: Annotated[Path, typer.Option(help="staging folder for the Kaggle dataset")] = Path(
        "experiments/v5/kaggle/feature_source"
    ),
) -> None:
    """P3: stage code, work list, prediction boxes and PCA for the Kaggle extraction."""
    from alce.object_errors.commands import run_prepare_feature_source

    typer.echo(run_prepare_feature_source(output))


@app.command("v5-train-object-heads")
def v5_train_object_heads() -> None:
    """P3: heads A (flat + hierarchical) and B1, with / without DINOv3 box features."""
    from alce.object_errors.heads_experiment import run_object_heads

    typer.echo(run_object_heads())


@app.command("v5-train-region-heads")
def v5_train_region_heads(
    variants: Annotated[
        list[str] | None, typer.Option(help="full / without_dinov3 / dinov3_only")
    ] = None,
    device: Annotated[str, typer.Option(help="torch device")] = "cuda",
) -> None:
    """P3: head B2 (heatmap + Poisson count) on the DINOv3 patch maps."""
    from alce.object_errors.heads_experiment import run_region_heads

    report = run_region_heads(variants, device)
    typer.echo({name: entry["best_epoch"] for name, entry in report.items()})


@app.command("v5-heads-report")
def v5_heads_report() -> None:
    """P3: RQ1-RQ3, DINOv3 ablation per branch, subgroups, calibration, failure cases."""
    from alce.object_errors.commands import v5_experiment_path
    from alce.object_errors.heads_report import run_heads_report

    run_heads_report()
    typer.echo(f"written to {v5_experiment_path('p3', 'ablation.json')}")


@app.command("v5-score-heads")
def v5_score_heads(
    splits: Annotated[
        list[str] | None, typer.Option(help="estimator_val / calibration (never final_test)")
    ] = None,
    device: Annotated[str, typer.Option(help="torch device for B2")] = "cuda",
) -> None:
    """P4: score splits with the heads locked in P3 (A, B1, B2) and the P2 count baseline."""
    from alce.object_errors.head_scoring import run_score_splits

    typer.echo(run_score_splits(splits or ["estimator_val", "calibration"], device))


@app.command("v5-b2-spatial-prior")
def v5_b2_spatial_prior() -> None:
    """P3 check: B2 cell recall against a spatial-prior baseline (train cell frequency)."""
    from alce.object_errors.spatial_prior import run_spatial_prior_check

    report = run_spatial_prior_check()
    typer.echo(report["results"])


@app.command("v5-delete-audit")
def v5_delete_audit(
    fetch_missing: Annotated[
        bool, typer.Option(help="download missing images with the Kaggle CLI (read-only)")
    ] = False,
) -> None:
    """P4: pictures of 40 DELETE pre-labels (high confidence + random) for a visual audit."""
    from alce.object_errors.delete_audit import run_delete_audit

    sample = run_delete_audit(fetch_missing)
    typer.echo(f"{len(sample)} pictures in experiments/v5/p4/delete_audit")


@app.command("v5-aggregation")
def v5_aggregation(
    skip_tuning: Annotated[
        bool, typer.Option(help="smoke run: first grid values instead of the cal-B selection")
    ] = False,
) -> None:
    """P4: calibrate (cal-A), select settings (cal-B), lock, report on estimator_val."""
    from alce.object_errors.aggregation_experiment import run_aggregation
    from alce.object_errors.commands import v5_experiment_path

    run_aggregation(skip_tuning)
    typer.echo(f"written to {v5_experiment_path('p4', 'aggregation_report.json')}")


@app.command("v5-followup")
def v5_followup() -> None:
    """P4.1: effort score, oracle component replacement, bias, quality-constrained diagnosis and
    DELETE-audit sensitivity on the locked P4 estimator_val outputs (no refit)."""
    from alce.object_errors.commands import v5_experiment_path
    from alce.object_errors.followup_analysis import run_followup

    run_followup()
    typer.echo(f"written to {v5_experiment_path('p4_1', 'followup_report.json')}")


@app.command("v5-corruption-experiment")
def v5_corruption_experiment(
    device: Annotated[str, typer.Option(help="torch device for the B2 head")] = "cuda",
) -> None:
    """P4.1: controlled corruption on an estimator_val development sample, scored by the locked
    P4 pipeline; retake acceptance tests (proposed thresholds) and their locked protocol."""
    from alce.object_errors.commands import v5_experiment_path
    from alce.object_errors.corruption_experiment import run_corruption_experiment

    run_corruption_experiment(device)
    typer.echo(f"written to {v5_experiment_path('p4_1', 'corruption_development_report.json')}")


@app.command("v5-retake-diagnostics")
def v5_retake_diagnostics() -> None:
    """P4.2 S0: retake-alignment diagnostics on the locked V5 artifacts (old formula, routes,
    box-level corruption, cal-B level cut points, missing-object separability, count
    recalibration potential). No model is trained; final_test is not read."""
    from alce.object_errors.commands import v5_experiment_path
    from alce.object_errors.retake_diagnostics import run_retake_diagnostics

    run_retake_diagnostics()
    typer.echo(f"written to {v5_experiment_path('p4_2', 'retake_diagnostics_report.json')}")


@app.command("v5-p4-2-features")
def v5_p4_2_features(
    overwrite: Annotated[bool, typer.Option(help="rebuild cached splits")] = False,
) -> None:
    """P4.2 S2/S2B inputs: pooled DINOv3 box features (visual verifier) and image-level visual
    features (hurdle count) from the cached patch maps, plus the pre-training data check."""
    from alce.object_errors.commands import v5_experiment_path
    from alce.object_errors.retake_alignment_data import run_build_features

    run_build_features(overwrite)
    typer.echo(f"written to {v5_experiment_path('p4_2', 'verifier_data_check.json')}")


@app.command("v5-retake-alignment")
def v5_retake_alignment(
    device: Annotated[str, typer.Option(help="torch device for the verifier")] = "cuda",
    retrain: Annotated[bool, typer.Option(help="refit the verifier and the A+V head")] = False,
) -> None:
    """P4.2 S1 / S2 / S2B: severity, visual box verifier (A+V), Duplicate Rule ablation, bounded
    hurdle count and per-component controlled-corruption responses (final_test not read)."""
    from alce.object_errors.commands import v5_experiment_path
    from alce.object_errors.retake_alignment import run_retake_alignment

    run_retake_alignment(device, retrain)
    typer.echo(f"written to {v5_experiment_path('p4_2', 'retake_alignment_report.json')}")


@app.command("v5-limit-analyses")
def v5_limit_analyses(
    device: Annotated[str, typer.Option(help="torch device for the B2 head")] = "cuda",
) -> None:
    """P4.2 limit analyses on the development corruption: effort-score numerator / denominator
    (GT count oracle, fixed clean reference, E[ADD] / E[DELETE] oracles) and severity
    numerator / denominator / oracle-input checks. Offline only; the formula is unchanged."""
    from alce.object_errors.commands import v5_experiment_path
    from alce.object_errors.limit_analyses import run_limit_analyses

    run_limit_analyses(device)
    typer.echo(f"written to {v5_experiment_path('p4_2', 'limit_analyses_report.json')}")


@app.command("v5-weak-detector")
def v5_weak_detector(
    device: Annotated[str, typer.Option(help="torch / ultralytics device")] = "cuda",
) -> None:
    """P4.2 S3: the same estimator_val images pre-labelled by the fine-tuned and the original
    COCO YOLO26s, both scored by the locked pipeline; paired report with group-bootstrap CIs."""
    from alce.object_errors.commands import v5_experiment_path
    from alce.object_errors.weak_detector import run_weak_detector

    run_weak_detector(device)
    typer.echo(f"written to {v5_experiment_path('p4_2', 'weak_detector_report.json')}")


@app.command("v5-severity-weighting")
def v5_severity_weighting(
    device: Annotated[str, typer.Option(help="torch device for the B2 head")] = "cuda",
) -> None:
    """P4.2 follow-up: expected true-class weighting of the predicted SQS against the
    assigned-class weighting (control), on natural errors and the development corruption."""
    from alce.object_errors.commands import v5_experiment_path
    from alce.object_errors.severity_weighting import run_severity_weighting

    run_severity_weighting(device)
    typer.echo(f"written to {v5_experiment_path('p4_2', 'severity_weighting_report.json')}")


@app.command("v5-protocol-lock")
def v5_protocol_lock(
    device: Annotated[str, typer.Option(help="torch device for the B2 head")] = "cuda",
) -> None:
    """P4.2 S5: re-run P4 / P4.1 with the final pipeline (Duplicate Rule), check parity with the
    baseline and write models/v5/final/final_protocol.json. Does not read final_test."""
    from alce.object_errors.commands import v5_experiment_path
    from alce.object_errors.protocol_lock import run_protocol_lock

    report = run_protocol_lock(device)
    typer.echo(json.dumps(report["acceptance_development"]["status_counts"]))
    typer.echo(f"written to {v5_experiment_path('p5_lock', 'protocol_lock_report.json')}")


@app.command("v5-final-evaluation")
def v5_final_evaluation(
    device: Annotated[str, typer.Option(help="torch device for B2 / the weak detector")] = "cuda",
    rehearsal: Annotated[
        bool, typer.Option(help="run the identical code on estimator_val (no final_test read)")
    ] = False,
    weak_detector: Annotated[bool, typer.Option(help="run the weak-detector test")] = True,
    resume: Annotated[
        bool, typer.Option(help="reuse the checkpoint written after the corruption stage")
    ] = False,
) -> None:
    """P5: the locked evaluation on final_test (historical reused holdout), once. Verifies every
    locked hash first; nothing is trained or tuned."""
    from alce.object_errors.final_evaluation import run_final_evaluation

    report = run_final_evaluation(device, weak_detector, rehearsal, resume)
    typer.echo(json.dumps(report["acceptance_final_test"]["status_counts"]))


@app.command("v5-serving-manifest")
def v5_serving_manifest() -> None:
    """P6: write models/v5/serving/manifest.json (sha256 of every run-time artifact of the
    serving engine) after verifying the locked P5 artifacts."""
    from alce.object_errors.serving_artifacts import build_serving_manifest

    manifest = build_serving_manifest()
    typer.echo(f"{len(manifest['files'])} files, region grid {manifest['region_grid']}")


@app.command("v5-serving-parity")
def v5_serving_parity(
    device: Annotated[str, typer.Option(help="torch device for B2 and the detector")] = "cuda",
) -> None:
    """P6: parity of the serving engine with the locked P5 outputs on final_test images
    (read-only comparison; nothing is tuned). Writes
    experiments/v5/p6/serving_parity_<device>.json
    ("cuda" and "cpu" are reported separately)."""
    from alce.object_errors.serving_artifacts import run_serving_parity

    report = run_serving_parity(device)
    summary = {
        key: value.get("passes")
        for key, value in report["level_a_cached_predictions"].items()
        if isinstance(value, dict) and "passes" in value
    }
    typer.echo(json.dumps(summary))


@app.command("v5-serve")
def v5_serve(
    host: str = "127.0.0.1",
    port: int = 8000,
    device: Annotated[
        str, typer.Option(help="cpu (deterministic, recommended by the P6.1 parity) or cuda")
    ] = "cpu",
    cvat_write: Annotated[
        bool, typer.Option(help="allow task creation / export in the SIMULATED sandbox")
    ] = False,
) -> None:
    """P6: V5 API (/v5/health, /v5/predict, /v5/images, /v5/demo-cases, /v5/report, /v5/cvat)
    with the locked P5 pipeline; verifies the serving manifest at start-up."""
    import uvicorn

    from alce.service.v5_api import V5Service, create_v5_app

    if host not in ("127.0.0.1", "localhost", "::1"):
        raise typer.BadParameter("The V5 demo API serves BDD images: use a loopback host.")
    uvicorn.run(
        create_v5_app(lambda: V5Service.from_artifacts(device, cvat_write)), host=host, port=port
    )


@app.command("v5-review")
def v5_review(
    step: Annotated[
        str,
        typer.Option(
            help="technical (V1) | decision | equal-quality | ablation | effort-variants | "
            "model-usefulness | sensitivity | resize | all; comma-separated for several"
        ),
    ] = "technical",
    device: str = "cpu",
) -> None:
    """Independent V5 review (exploratory, estimator_val only): writes
    experiments/v5/review/<step>.json. final_test is not read."""
    if step == "technical":
        from alce.service.v5_technical_check import run_technical_check

        report = run_technical_check(device)
        typer.echo(json.dumps(report["stage_parity"]["verdicts"], indent=1))
        return
    from alce.object_errors.review_analysis import STEPS, run_review

    steps = list(STEPS) if step == "all" else [s.strip() for s in step.split(",")]
    unknown = [s for s in steps if s not in STEPS]
    if unknown:
        raise typer.BadParameter(f"unknown step: {', '.join(unknown)}")
    typer.echo(json.dumps(run_review(steps), indent=1))


@app.command("v5-qc-feasibility")
def v5_qc_feasibility() -> None:
    """Quality-constrained decision, feasibility stage (exploratory; cal-B + estimator_val):
    writes experiments/v5/qc/feasibility.json. final_test is not read."""
    from alce.object_errors.quality_constrained import run_feasibility

    report = run_feasibility()
    typer.echo(json.dumps(sorted(report["targets"]), indent=1))


@app.command("v5-qc-lock")
def v5_qc_lock() -> None:
    """Lock the v5-qc protocol on cal-B (multipliers, best single and manual options per target):
    writes models/v5/qc/qc_protocol.json. final_test is not read."""
    from alce.object_errors.quality_constrained_protocol import lock_protocol

    protocol = lock_protocol()
    typer.echo(json.dumps({t: e["multiplier"] for t, e in protocol["targets"].items()}, indent=1))


@app.command("v5-qc-parity")
def v5_qc_parity(device: str = typer.Option("cpu", help="cpu or cuda")) -> None:
    """Serving (one image per call, heads recomputed) against the offline batch v5-qc decision
    on seeded estimator_val images: writes experiments/v5/qc/serving_parity.json."""
    from alce.object_errors.quality_constrained_protocol import serving_parity

    typer.echo(json.dumps(serving_parity(device), indent=1))


@app.command("v5-qc-final")
def v5_qc_final() -> None:
    """The one v5-qc final evaluation on final_test (historical holdout, reused once after the
    lock): writes experiments/v5/qc_final/. Refuses to run twice."""
    from alce.object_errors.quality_constrained_protocol import run_final_evaluation

    report = run_final_evaluation()
    typer.echo(json.dumps(sorted(report["targets"]), indent=1))


@app.command("v5-cvat-check")
def v5_cvat_check() -> None:
    """P6: read-only CVAT preflight (server / SDK versions, authentication, sandbox project,
    labels, alce_* schema, import / export formats). Sends GET requests only."""
    from alce.annotation.v5_cvat_commands import run_preflight

    report = run_preflight()
    shown = {k: v for k, v in report.items() if k not in ("sandbox_tasks",)}
    typer.echo(json.dumps(shown, indent=1))


@app.command("v5-cvat-sandbox-schema")
def v5_cvat_sandbox_schema(
    apply: Annotated[bool, typer.Option(help="write the change (team-lead approval)")] = False,
) -> None:
    """P6: add the alce_* attributes and the alce_check_region label to the SIMULATED sandbox
    project (labels are added only). Without --apply only the needed change is shown."""
    from alce.annotation.v5_cvat_commands import run_apply_schema

    report = run_apply_schema(apply)
    typer.echo(json.dumps({k: v for k, v in report.items() if k != "labels_after"}, indent=1))


@app.command("v5-cvat-round-trip")
def v5_cvat_round_trip(
    device: Annotated[str, typer.Option(help="device of the serving engine")] = "cpu",
) -> None:
    """P6: real round-trip in the SIMULATED sandbox: one task per routed workflow, export,
    coordinate / class comparison, idempotency and removal of alce_* metadata."""
    from alce.annotation.v5_cvat_commands import run_round_trip

    report = run_round_trip(device)
    typer.echo(
        json.dumps(
            {
                "passed": report["passed"],
                "workflows": {k: v["passed"] for k, v in report["results"].items()},
                "technical_manual_task": report["technical_manual_task"]["passed"],
            }
        )
    )


@app.command("v5-targeted-flag-check")
def v5_targeted_flag_check(
    device: Annotated[str, typer.Option(help="device of the serving engine")] = "cpu",
) -> None:
    """P6: why the locked Targeted policy flags no pre-label box, and the engine -> API -> CVAT
    plan mapping of its flags (read-only; experiments/v5/p6/targeted_flag_check.json)."""
    from alce.annotation.v5_cvat_commands import run_targeted_flag_check

    report = run_targeted_flag_check(device)
    typer.echo(json.dumps({k: v for k, v in report.items() if k != "mapping"}, indent=1))


@app.command("v5-smoke-test")
def v5_smoke_test(
    device: Annotated[str, typer.Option(help="device of the engine and the detector")] = "cpu",
    limit: Annotated[int, typer.Option(help="fixture images")] = 20,
) -> None:
    """P6.5: end-to-end smoke test and latency of the V5 API on the fixture images
    (experiments/v5/p6/smoke_<device>.json). CVAT stays read-only."""
    from alce.service.v5_smoke import run_smoke_test

    report = run_smoke_test(device, limit)
    typer.echo(
        json.dumps(
            {
                "passed": report["passed"],
                "payload_problems": report["payload_problems"],
                "checks": report["checks"],
                "latency_seconds_warm": report["latency_seconds_warm"],
                "startup_seconds": report["startup_seconds"],
            },
            indent=1,
        )
    )


@app.command("v5-p6-acceptance")
def v5_p6_acceptance() -> None:
    """P6.5: technical acceptance of P6 from the stored reports
    (experiments/v5/p6/p6_acceptance.json)."""
    from alce.service.v5_smoke import run_p6_acceptance

    typer.echo(json.dumps(run_p6_acceptance(), indent=1))


for _registered in app.registered_commands:
    _name = _registered.name or _registered.callback.__name__.replace("_", "-")
    _registered.callback = timed(_name, _registered.callback)

if __name__ == "__main__":
    app()

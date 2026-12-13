"""Stage-by-stage pipeline CLI: `python -m alce.pipeline <stage>` or `alce`.

Data layout under paths.data:
  manifests/manifest.parquet              inference store: no GT counts
  targets/ground_truth.parquet            target store: GT boxes (offline only)
  targets/targets.parquet                 operation / quality / cost targets
  yolo_dataset/                           detector_train + detector_val only
  predictions/<split>/part-*.parquet      frozen pre-labels
  features/<split>/part-*.parquet         `extract-features` output (kept for reproduction)
  derived/v5/                             V5 object-centric artifacts
Models under paths.models (detector/, v5/), reports under paths.experiments.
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

app = typer.Typer(help="ALCE pipeline: BDD100K pre-labels, V5 error estimation and v5-qc.")


@app.callback()
def load_secrets_from_environment_file() -> None:
    """Every command sees HF_TOKEN and the CVAT settings of `.env`."""
    read_environment_file()


config_app = typer.Typer(help="Inspect configuration.")
app.add_typer(config_app, name="config")

ShardOption = Annotated[str, typer.Option(help="i/N: process the i-th of N slices of images")]
DeviceOption = Annotated[str, typer.Option(help="cuda device index, 'cpu' or 'cuda'")]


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

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from .dataset_audit import resolve_annotation_root


REQUIRED_CONFIG_FIELDS = (
    "dataset_root",
    "image_root",
    "weathersyn_qwen_root",
    "model_path",
    "keyword_map",
    "rules",
    "ablations",
    "output_root",
)


def _resolve_path(value: str, base: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def load_benchmark_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError("benchmark config must be a JSON object")
    missing = [field for field in REQUIRED_CONFIG_FIELDS if field not in config]
    if missing:
        raise ValueError(f"benchmark config is missing fields: {missing}")
    base = path.resolve().parent
    for field in (
        "dataset_root",
        "image_root",
        "weathersyn_qwen_root",
        "keyword_map",
        "rules",
        "ablations",
        "output_root",
        "location_metadata",
        "project_root",
    ):
        if config.get(field):
            config[field] = str(_resolve_path(str(config[field]), base))
    config.setdefault("project_root", str(Path(__file__).resolve().parents[1]))
    config.setdefault("python", "python3")
    config.setdefault("device", "cuda")
    config.setdefault("num_shards", 1)
    config.setdefault("model_base", "Qwen/Qwen3-VL-8B-Instruct")
    config.setdefault("task_mode", "official_controlled")
    config.setdefault("episode_exclusion_days", 3)
    config.setdefault("episode_exclusion_scope", "global")
    config.setdefault("expansion_budget", 128)
    config.setdefault("max_report_attempts", 3)
    config.setdefault("temperature", 0.2)
    config.setdefault("max_new_tokens", 700)
    if int(config["num_shards"]) <= 0:
        raise ValueError("num_shards must be positive")
    if config["task_mode"] not in {"official_controlled", "free_report"}:
        raise ValueError("task_mode must be official_controlled or free_report")
    return config


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name.replace("w/o_", "without_"))


def _job(
    job_id: str,
    stage: str,
    command: Sequence[str],
    dependencies: Sequence[str],
    outputs: Sequence[Path],
) -> dict:
    return {
        "id": job_id,
        "stage": stage,
        "command": [str(item) for item in command],
        "dependencies": list(dependencies),
        "outputs": [str(path) for path in outputs],
    }


def build_benchmark_manifest(config: Mapping[str, Any]) -> dict:
    python = str(config["python"])
    module = [python, "-B", "-m"]
    dataset_root = Path(str(config["dataset_root"]))
    annotation_root = resolve_annotation_root(dataset_root)
    image_root = Path(str(config["image_root"]))
    qwen_root = Path(str(config["weathersyn_qwen_root"]))
    keyword_map = Path(str(config["keyword_map"]))
    rules = Path(str(config["rules"]))
    ablation_path = Path(str(config["ablations"]))
    output_root = Path(str(config["output_root"]))
    train_questions = annotation_root / "sft" / "annotation_train_merged.json"
    test_questions = annotation_root / "test" / "annotation_test_merged.json"
    num_shards = int(config["num_shards"])
    with ablation_path.open(encoding="utf-8") as handle:
        ablation_payload = json.load(handle)
    if not isinstance(ablation_payload, Mapping) or not ablation_payload:
        raise ValueError("ablation config must be a non-empty object")
    ablation_names = tuple(str(name) for name in ablation_payload)

    jobs: list[dict] = []
    audit_output = output_root / "audit" / "dataset_audit.json"
    jobs.append(
        _job(
            "dataset_audit",
            "audit",
            [
                *module,
                "cwm.dataset_audit_cli",
                str(dataset_root),
                str(keyword_map),
                str(audit_output),
                "--image-root",
                str(image_root),
            ],
            [],
            [audit_output],
        )
    )

    model_flags = [
        "--weathersyn-qwen-root", str(qwen_root),
        "--model-path", str(config["model_path"]),
        "--device", str(config["device"]),
    ]
    if config.get("model_base"):
        model_flags.extend(["--model-base", str(config["model_base"])])
    if config.get("load_4bit"):
        model_flags.append("--load-4bit")
    if config.get("load_8bit"):
        model_flags.append("--load-8bit")
    if config.get("disable_flash_attention"):
        model_flags.append("--disable-flash-attention")

    location_flags: list[str] = []
    if config.get("location_metadata"):
        location_flags = ["--location-metadata", str(config["location_metadata"])]

    train_parts: list[Path] = []
    train_job_ids: list[str] = []
    for shard_index in range(num_shards):
        part = output_root / "cache" / f"sft.part-{shard_index:03d}-of-{num_shards:03d}.jsonl"
        job_id = f"cache_sft_{shard_index:03d}"
        train_parts.append(part)
        train_job_ids.append(job_id)
        jobs.append(
            _job(
                job_id,
                "cache_sft",
                [
                    *module, "cwm.observation_cache_cli",
                    str(train_questions), str(image_root), str(rules), str(part),
                    *model_flags, *location_flags,
                    "--num-shards", str(num_shards),
                    "--shard-index", str(shard_index), "--resume",
                ],
                ["dataset_audit"],
                [part],
            )
        )
    train_cache = output_root / "cache" / "sft_observations.jsonl"
    jobs.append(
        _job(
            "merge_sft_cache",
            "merge_sft_cache",
            [
                *module, "cwm.jsonl_merge_cli", str(train_cache),
                *(str(path) for path in train_parts),
                "--reference-questions", str(train_questions),
                "--expected-count", "6344",
            ],
            train_job_ids,
            [train_cache],
        )
    )

    calibrated_rules = output_root / "memory" / "calibrated_rules.json"
    calibration_report = output_root / "memory" / "calibration_report.json"
    jobs.append(
        _job(
            "calibrate_memory",
            "calibrate",
            [
                *module, "cwm.calibrate_cli", str(train_questions), str(train_cache),
                str(keyword_map), str(rules), str(calibrated_rules),
                str(calibration_report),
            ],
            ["merge_sft_cache"],
            [calibrated_rules, calibration_report],
        )
    )
    memory_audit = output_root / "memory" / "memory_audit.json"
    jobs.append(
        _job(
            "audit_memory",
            "audit_memory",
            [*module, "cwm.memory_audit_cli", str(calibrated_rules), str(memory_audit)],
            ["calibrate_memory"],
            [memory_audit],
        )
    )

    test_parts: list[Path] = []
    test_job_ids: list[str] = []
    for shard_index in range(num_shards):
        part = output_root / "cache" / f"test.part-{shard_index:03d}-of-{num_shards:03d}.jsonl"
        job_id = f"cache_test_{shard_index:03d}"
        test_parts.append(part)
        test_job_ids.append(job_id)
        jobs.append(
            _job(
                job_id,
                "cache_test",
                [
                    *module, "cwm.observation_cache_cli",
                    str(test_questions), str(image_root), str(calibrated_rules), str(part),
                    *model_flags, *location_flags,
                    "--num-shards", str(num_shards),
                    "--shard-index", str(shard_index), "--resume",
                ],
                ["audit_memory"],
                [part],
            )
        )
    test_cache = output_root / "cache" / "test_observations.jsonl"
    jobs.append(
        _job(
            "merge_test_cache",
            "merge_test_cache",
            [
                *module, "cwm.jsonl_merge_cli", str(test_cache),
                *(str(path) for path in test_parts),
                "--reference-questions", str(test_questions),
                "--expected-count", "1292",
            ],
            test_job_ids,
            [test_cache],
        )
    )

    eval_jobs: list[str] = []
    export_jobs: list[str] = []
    metric_inputs: list[str] = []
    official_claim_commands: list[str] = []
    for ablation_name in ablation_names:
        slug = _slug(ablation_name)
        inference_parts: list[Path] = []
        inference_job_ids: list[str] = []
        for shard_index in range(num_shards):
            part = output_root / "predictions" / slug / f"part-{shard_index:03d}-of-{num_shards:03d}.jsonl"
            job_id = f"infer_{slug}_{shard_index:03d}"
            inference_parts.append(part)
            inference_job_ids.append(job_id)
            jobs.append(
                _job(
                    job_id,
                    "infer",
                    [
                        *module, "cwm.two_pass_cli",
                        str(test_questions), str(image_root), str(calibrated_rules), str(part),
                        *model_flags, *location_flags,
                        "--observation-cache", str(test_cache),
                        "--history-json", str(train_questions),
                        "--history-observations", str(train_cache),
                        "--keywords", str(keyword_map),
                        "--ablation-config", str(ablation_path),
                        "--ablation", ablation_name,
                        "--task-mode", str(config["task_mode"]),
                        "--episode-exclusion-days", str(config["episode_exclusion_days"]),
                        "--episode-exclusion-scope", str(config["episode_exclusion_scope"]),
                        "--expansion-budget", str(config["expansion_budget"]),
                        "--max-report-attempts", str(config["max_report_attempts"]),
                        "--temperature", str(config["temperature"]),
                        "--max-new-tokens", str(config["max_new_tokens"]),
                        "--num-shards", str(num_shards),
                        "--shard-index", str(shard_index), "--resume",
                    ],
                    ["merge_test_cache"],
                    [part],
                )
            )
        predictions = output_root / "predictions" / slug / "predictions.jsonl"
        merge_job_id = f"merge_predictions_{slug}"
        jobs.append(
            _job(
                merge_job_id,
                "merge_predictions",
                [
                    *module, "cwm.jsonl_merge_cli", str(predictions),
                    *(str(path) for path in inference_parts),
                    "--reference-questions", str(test_questions),
                    "--expected-count", "1292",
                ],
                inference_job_ids,
                [predictions],
            )
        )
        metrics = output_root / "metrics" / f"{slug}.cwm.json"
        eval_job_id = f"evaluate_{slug}"
        jobs.append(
            _job(
                eval_job_id,
                "evaluate",
                [
                    *module, "cwm.eval_cli", str(predictions), str(keyword_map),
                    "--out", str(metrics),
                ],
                [merge_job_id],
                [metrics],
            )
        )
        eval_jobs.append(eval_job_id)
        metric_inputs.append(f"{ablation_name}:cwm={metrics}")

        lexical_metrics = output_root / "metrics" / f"{slug}.official_lexical.json"
        lexical_job_id = f"official_lexical_{slug}"
        jobs.append(
            _job(
                lexical_job_id,
                "official_lexical",
                [
                    *module, "cwm.official_lexical_cli", str(predictions),
                    str(lexical_metrics),
                ],
                [merge_job_id],
                [lexical_metrics],
            )
        )
        eval_jobs.append(lexical_job_id)
        metric_inputs.append(f"{ablation_name}:official_lexical={lexical_metrics}")

        official_root = output_root / "official_weather_syn"
        export_manifest = (
            official_root / f"output_qwen_cwm_{slug}" / "cwm_export_manifest.json"
        )
        export_job_id = f"official_export_{slug}"
        jobs.append(
            _job(
                export_job_id,
                "official_export",
                [
                    *module, "cwm.official_export_cli", str(predictions),
                    str(official_root), f"cwm_{slug}",
                ],
                [merge_job_id],
                [export_manifest],
            )
        )
        export_jobs.append(export_job_id)
        official_script = (
            qwen_root
            / "evaluate"
            / "automatic_claim_evaluation"
            / "eval_llm_keyword_multi.py"
        )
        official_score = (
            qwen_root / "evaluate" / "automatic_claim_evaluation" / "score.py"
        )
        official_claim_commands.append(
            "cd "
            + shlex.quote(str(qwen_root.parent))
            + " && PYTHONPATH="
            + shlex.quote(str(qwen_root / "baseline"))
            + " "
            + shlex.quote(python)
            + " "
            + shlex.quote(str(official_script))
            + " --model qwen --dpo_type "
            + shlex.quote(f"cwm_{slug}")
            + " --folder "
            + shlex.quote(str(official_root))
            + "\n"
            + shlex.quote(python)
            + " "
            + shlex.quote(str(official_score))
            + " --result_folder "
            + shlex.quote(f"result_correctness_qwen_cwm_{slug}")
            + " --base_path "
            + shlex.quote(str(official_root))
            + " --map_json_path "
            + shlex.quote(str(keyword_map))
        )

    aggregate = output_root / "metrics" / "all_cwm_metrics.json"
    jobs.append(
        _job(
            "aggregate_metrics",
            "aggregate",
            [*module, "cwm.metrics_aggregate_cli", str(aggregate), *metric_inputs],
            [*eval_jobs, *export_jobs],
            [aggregate],
        )
    )
    return {
        "schema_version": "cwm-benchmark-manifest-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "project_root": str(config["project_root"]),
        "output_root": str(output_root),
        "dataset_policy": {
            "persistent_memory_history": "sft only",
            "test": "2022 held out",
            "rft_dpo_as_history": "forbidden due to SFT event duplication",
        },
        "task_mode": config["task_mode"],
        "num_shards": num_shards,
        "ablations": list(ablation_names),
        "job_count": len(jobs),
        "official_semantic_claim_evaluation": {
            "automated": False,
            "reason": (
                "WeatherSyn's released script requires a separately served "
                "Qwen2.5-72B-Instruct OpenAI-compatible endpoint. Per-city inputs are exported."
            ),
            "commands_from_weathersyn_qwen_root": official_claim_commands,
        },
        "jobs": jobs,
    }


def benchmark_preflight(config: Mapping[str, Any]) -> dict:
    checks: list[dict] = []

    def check(name: str, ok: bool, detail: str, warning: bool = False) -> None:
        checks.append(
            {
                "name": name,
                "status": "ok" if ok else ("warning" if warning else "error"),
                "detail": detail,
            }
        )

    paths = {
        "dataset_root": Path(str(config["dataset_root"])),
        "image_root": Path(str(config["image_root"])),
        "keyword_map": Path(str(config["keyword_map"])),
        "rules": Path(str(config["rules"])),
        "ablations": Path(str(config["ablations"])),
    }
    for name, path in paths.items():
        expected = path.is_dir() if name.endswith("root") else path.is_file()
        check(name, expected, str(path))
    qwen_utils = Path(str(config["weathersyn_qwen_root"])) / "src" / "utils.py"
    check("weathersyn_qwen_root", qwen_utils.is_file(), str(qwen_utils))
    if config.get("location_metadata"):
        location = Path(str(config["location_metadata"]))
        check("location_metadata", location.is_file(), str(location))

    model_value = str(config["model_path"])
    model_path = Path(model_value).expanduser()
    local_model_requested = model_value.startswith(("/", ".", "~"))
    if local_model_requested:
        check("model_path", model_path.exists(), str(model_path))
    else:
        check(
            "model_path",
            False,
            f"remote Hugging Face model ID {model_value}; network/cache not verified",
            warning=True,
        )

    image_root = paths["image_root"]
    if image_root.is_dir():
        png_count = sum(1 for _ in image_root.glob("*.png"))
        check(
            "flat_png_count",
            png_count == 91632,
            f"found {png_count}; official four-split audit expects 91632",
        )

    python = str(config["python"])
    runtime_probe = (
        "import json; result={}; "
        "\nfor name in ['torch','transformers','PIL','qwen_vl_utils','sacrebleu','rouge_score','nltk']:\n"
        " try:\n  __import__(name); result[name]=True\n"
        " except Exception as e:\n  result[name]=False\n"
        "\ntry:\n import torch; result['cuda']=bool(torch.cuda.is_available())\n"
        "except Exception:\n result['cuda']=False\n"
        "print(json.dumps(result))"
    )
    try:
        probe = subprocess.run(
            [python, "-c", runtime_probe],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        payload = json.loads(probe.stdout.strip()) if probe.returncode == 0 else {}
        for dependency in (
            "torch", "transformers", "PIL", "qwen_vl_utils",
            "sacrebleu", "rouge_score", "nltk",
        ):
            check(
                f"python_dependency:{dependency}",
                bool(payload.get(dependency)),
                f"interpreter={python}",
            )
        if str(config["device"]).startswith("cuda"):
            check("cuda_available", bool(payload.get("cuda")), f"interpreter={python}")
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        check("python_runtime", False, f"cannot probe {python}: {exc}")

    output_root = Path(str(config["output_root"]))
    existing_parent = output_root
    while not existing_parent.exists() and existing_parent != existing_parent.parent:
        existing_parent = existing_parent.parent
    try:
        free_bytes = shutil.disk_usage(existing_parent).free
        check(
            "output_disk_free",
            free_bytes >= 5 * 1024**3,
            f"{free_bytes / 1024**3:.1f} GiB free at {existing_parent}",
        )
    except OSError as exc:
        check("output_disk_free", False, str(exc))
    return {
        "schema_version": "cwm-benchmark-preflight-v1",
        "ready": not any(item["status"] == "error" for item in checks),
        "checks": checks,
    }


def _command_hash(command: Sequence[str]) -> str:
    return hashlib.sha256(json.dumps(list(command)).encode()).hexdigest()


def execute_manifest(
    manifest: Mapping[str, Any], selected_stages: frozenset[str] | None = None
) -> dict:
    output_root = Path(str(manifest["output_root"]))
    state_root = output_root / ".cwm_job_state"
    log_root = output_root / "logs"
    state_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)
    states: dict[str, str] = {}
    known_jobs = {str(job["id"]): job for job in manifest["jobs"]}
    for job in manifest["jobs"]:
        job_id = str(job["id"])
        if selected_stages is not None and str(job["stage"]) not in selected_stages:
            states[job_id] = "not_selected"
            continue
        unmet = [
            dep
            for dep in job["dependencies"]
            if states.get(dep) not in {"complete", "skipped"}
            and not _valid_done_marker(state_root, known_jobs[dep])
        ]
        if unmet:
            states[job_id] = "dependency_unmet"
            continue
        if _valid_done_marker(state_root, job):
            states[job_id] = "skipped"
            continue
        for raw_output in job["outputs"]:
            Path(str(raw_output)).parent.mkdir(parents=True, exist_ok=True)
        log_path = log_root / f"{job_id}.log"
        with log_path.open("w", encoding="utf-8") as log:
            completed = subprocess.run(
                list(job["command"]),
                cwd=str(manifest["project_root"]),
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if completed.returncode != 0:
            states[job_id] = "failed"
            break
        missing_outputs = [
            path for path in job["outputs"] if not Path(str(path)).exists()
        ]
        if missing_outputs:
            states[job_id] = "failed_missing_output"
            break
        marker = {
            "job_id": job_id,
            "command_sha256": _command_hash(job["command"]),
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "outputs": list(job["outputs"]),
        }
        (state_root / f"{job_id}.json").write_text(
            json.dumps(marker, indent=2) + "\n", encoding="utf-8"
        )
        states[job_id] = "complete"
    return {
        "complete": all(
            state in {"complete", "skipped", "not_selected"}
            for state in states.values()
        ) and not any(state.startswith("failed") for state in states.values()),
        "states": states,
    }


def _valid_done_marker(state_root: Path, job: Mapping[str, Any]) -> bool:
    marker_path = state_root / f"{job['id']}.json"
    if not marker_path.is_file():
        return False
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        marker.get("command_sha256") == _command_hash(job["command"])
        and all(Path(str(path)).exists() for path in job["outputs"])
    )

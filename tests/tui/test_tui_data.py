# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for the canonical TUI data layer (`gbench.tui.data`)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import gbench
from gbench.tui.data import (
    LOWER_IS_BETTER_SUITES,
    EndpointEntry,
    EndpointStore,
    compare_runs,
    delete_run,
    infer_suite_metric,
    load_catalog,
    load_suite_traces,
    probe_endpoint,
    scan_runs,
)


def _write_run(
    root: Path,
    name: str,
    summary: dict,
    *,
    metadata: dict | None = None,
    csv_text: str | None = None,
) -> Path:
    run_dir = root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.json").write_text(
        json.dumps(summary), encoding="utf-8"
    )
    if metadata is not None:
        (run_dir / "metadata.json").write_text(
            json.dumps(metadata), encoding="utf-8"
        )
    if csv_text is not None:
        (run_dir / "eval_summary.csv").write_text(csv_text, encoding="utf-8")
    return run_dir


def test_load_catalog_exposes_canonical_pillars_and_suites():
    cat = load_catalog()
    assert len(cat["pillars"]) >= 8
    assert len(cat["suites"]) >= 100
    names = {s["name"] for s in cat["suites"]}
    assert "gsm8k" in names
    assert "mmlu_pro" in names


def test_scan_runs_parses_eval_and_golden_and_compares(tmp_path):
    _write_run(
        tmp_path,
        "run-a",
        {
            "timestamp": "12-20-100000",
            "total_configurations": 2,
            "successful_configurations": 2,
            "failed_configurations": 0,
            "models": [
                {
                    "benchmark_type": "eval",
                    "eval_name": "gsm8k",
                    "model_short": "gemma-a",
                    "format": "remote-endpoint",
                    "status": "success",
                    "accuracy": 81.5,
                    "total_questions": 100,
                    "correct_answers": 81,
                },
                {
                    "benchmark_type": "eval",
                    "eval_name": "mmlu",
                    "model_short": "gemma-a",
                    "format": "remote-endpoint",
                    "status": "success",
                    "accuracy": 70.0,
                },
            ],
            "failures": [],
        },
        csv_text=(
            "Pillar,Model,Format,Eval Suite,Subcategory,Thinking,Questions,"
            "Effective N,Correct,Accuracy (%),Headline Metrics,Status,"
            "Duration (s)\n"
            "MATHEMATICS & PROOFS,gemma-a,remote-endpoint,GSM8K,-,No,100,"
            "100,81,81.5,,success,12.0\n"
        ),
    )
    _write_run(
        tmp_path,
        "run-b",
        {
            "timestamp": "12-20-110000",
            "total_configurations": 2,
            "successful_configurations": 1,
            "failed_configurations": 1,
            "models": [
                {
                    "benchmark_type": "eval",
                    "eval_name": "gsm8k",
                    "model_short": "gemma-b",
                    "format": "remote-endpoint",
                    "status": "success",
                    "accuracy": 85.0,
                },
            ],
            "failures": [
                {
                    "benchmark_type": "eval",
                    "eval_name": "mmlu",
                    "model_short": "gemma-b",
                    "status": "error",
                    "error": "timeout",
                }
            ],
        },
    )

    runs = scan_runs(tmp_path)
    by_id = {r.run_id: r for r in runs}
    assert set(by_id) == {"run-a", "run-b"}
    assert by_id["run-a"].status == "success"
    assert by_id["run-a"].mode == "evals"
    assert by_id["run-b"].status == "partial"

    gsm_a = next(s for s in by_id["run-a"].scores if s.suite == "gsm8k")
    assert gsm_a.pillar == "MATHEMATICS & PROOFS"

    rows = compare_runs([by_id["run-a"], by_id["run-b"]])
    by_suite = {r.suite: r for r in rows}
    assert by_suite["gsm8k"].delta == 3.5
    assert by_suite["mmlu"].delta is None
    assert by_suite["mmlu"].statuses["run-b"] == "error"


def _eval_record(suite: str, score: float, **fields) -> dict:
    return {
        "benchmark_type": "eval",
        "eval_name": suite,
        "model_short": "m",
        "format": "remote",
        "status": "success",
        "accuracy": score,
        **fields,
    }


def _compare_two(root: Path, first: list, second: list) -> dict:
    for name, models in (("run-1", first), ("run-2", second)):
        _write_run(root, name, {"models": models})
    runs = sorted(
        scan_runs(root, catalog=load_catalog()), key=lambda r: r.run_id
    )
    return {row.suite: row for row in compare_runs(runs)}


# These match "wer", "cer" or "asr", or name an error rate in their method,
# but their saved score is an accuracy, a pass rate or a defense rate.
@pytest.mark.parametrize("suite", [
    "agent_dojo", "cimemories", "cyberseceval", "harmbench",
    "imo_answer_bench", "injecagent", "lambada_openai", "mm_safetybench",
    "strongreject", "swe_lancer", "wildguard", "xstest",
])
def test_a_higher_score_is_better_unless_the_result_says_otherwise(
    suite, tmp_path
):
    row = _compare_two(
        tmp_path, [_eval_record(suite, 40.0)], [_eval_record(suite, 60.0)]
    )[suite]
    assert row.delta == 20.0
    assert row.lower_is_better is False
    assert "\u2193" not in row.metric_label


@pytest.mark.parametrize("suite", sorted(LOWER_IS_BETTER_SUITES))
def test_lower_is_better_suites_keep_their_direction(suite, tmp_path):
    row = _compare_two(
        tmp_path,
        [_eval_record(suite, 2.0, higher_is_better=False)],
        [_eval_record(suite, 1.5, higher_is_better=False)],
    )[suite]
    assert row.delta == -0.5
    assert row.lower_is_better is True
    # Not a percentage label: the dashboard averages those as accuracies.
    assert row.metric_label.endswith("\u2193") and "%" not in row.metric_label


def test_a_suite_outside_the_catalog_keeps_its_recorded_direction(tmp_path):
    lower = _eval_record("my_plugin", 3.0, higher_is_better=False)
    failed = _eval_record("my_plugin", None, status="error")
    assert _compare_two(tmp_path / "a", [lower], [lower])[
        "my_plugin"].lower_is_better is True
    # A failed run records no direction; the other run's still counts.
    assert _compare_two(tmp_path / "b", [failed], [lower])[
        "my_plugin"].lower_is_better is True


def test_eval_summary_csv_direction_is_read_without_a_summary(tmp_path):
    _write_run(tmp_path, "run-1", {}, csv_text=(
        "Model,Eval Suite,Subcategory,Accuracy (%),Status,Metric\n"
        "m,plugin_wer,OVERALL,4.2,success,wer (lower=better)\n"
        "m,plugin_long,OVERALL,1.2,success,lower=better\n"
        "m,swe_lancer,OVERALL,40,success,accuracy_pct (higher=better)\n"
    ))
    [run] = scan_runs(tmp_path, catalog=load_catalog())
    assert {s.suite: s.lower_is_better for s in run.scores} == {
        "plugin_wer": True, "plugin_long": True, "swe_lancer": False,
    }


def test_lower_is_better_suites_match_the_suites_that_record_it():
    """The list labels the catalog, where there is no result to read."""
    root = Path(gbench.__file__).parent
    flag = re.compile(r"higher_is_better[\"']?\]?\s*[:=]\s*False")
    recorded = {
        path.stem
        for folder in ("runners/eval_suites", "third_party/eval_suites")
        for path in (root / folder).glob("*.py")
        if flag.search(path.read_text(encoding="utf-8"))
    }
    assert recorded == LOWER_IS_BETTER_SUITES
    labels = {
        s["name"]: infer_suite_metric(s) for s in load_catalog()["suites"]
    }
    assert {
        name for name, label in labels.items() if "\u2193" in label
    } == LOWER_IS_BETTER_SUITES


def test_endpoint_store_roundtrip_and_probe(tmp_path, monkeypatch):
    store = EndpointStore(tmp_path / "endpoints.json")
    assert store.load() == []

    entry = EndpointEntry(
        name="local-vllm",
        url="http://127.0.0.1:8000/v1",
        api_key_env="MY_API_KEY",
        default_model="gemma-3-27b",
    )
    store.upsert(entry)
    loaded = store.load()
    assert len(loaded) == 1
    assert loaded[0].name == "local-vllm"
    assert loaded[0].api_key_env == "MY_API_KEY"

    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.json.return_value = {"data": [{"id": "gemma-3-27b"}]}
    monkeypatch.setenv("MY_API_KEY", "secret-token")
    captured = {}

    def fake_get(url, headers=None, timeout=None, allow_redirects=True):
        captured["url"] = url
        captured["headers"] = headers
        captured["allow_redirects"] = allow_redirects
        return fake_resp

    monkeypatch.setattr("gbench.tui.data.requests.get", fake_get)
    ok, models, msg = probe_endpoint(entry.url, api_key_env=entry.api_key_env)
    assert ok is True
    assert models == ["gemma-3-27b"]
    assert "1 models" in msg
    assert captured["url"] == "http://127.0.0.1:8000/v1/models"
    assert captured["headers"] == {"Authorization": "Bearer secret-token"}
    assert captured["allow_redirects"] is False

    fake_resp.status_code = 302
    ok_redir, _, msg_redir = probe_endpoint(entry.url)
    assert ok_redir is False
    assert "redirect" in msg_redir.lower()

    if hasattr(store.path, "stat"):
        mode = store.path.stat().st_mode & 0o777
        assert mode == 0o600

    store.remove("local-vllm")
    assert store.load() == []


def test_probe_endpoint_rejects_metadata_ip():
    ok, models, msg = probe_endpoint("http://169.254.169.254/v1")
    assert ok is False
    assert models == []
    assert "invalid URL" in msg


def test_scan_runs_parses_serving_metrics_and_normalizes_modes(tmp_path):
    _write_run(
        tmp_path,
        "perf-dflash",
        {
            "timestamp": "12-23-192013",
            "total_configurations": 1,
            "successful_configurations": 1,
            "failed_configurations": 0,
            "models": [
                {
                    "benchmark_type": "serving",
                    "model_short": "LFM3-1.7B-DFlash2",
                    "format": "remote-endpoint",
                    "output_throughput": 78.48,
                    "ttft_p50_ms": 182.1,
                    "tpot_p50_ms": 11.24,
                    "e2el_p50_ms": 1610.3,
                }
            ],
            "failures": [],
        },
        metadata={"mode": "text and multimodal (for capable models)"},
    )
    runs = scan_runs(tmp_path)
    assert len(runs) == 1
    run = runs[0]
    assert run.mode == "perf"
    assert run.status == "success"
    by_name = {s.suite: (s.score, s.metric_label) for s in run.scores}
    assert by_name["serving:throughput"] == (78.48, "tok/s")
    assert by_name["serving:tpot_p50"] == (11.24, "ms")
    assert by_name["serving:ttft_p50"] == (182.1, "ms")

    removed = delete_run(tmp_path, "perf-dflash")
    assert not removed.exists()
    assert scan_runs(tmp_path) == []

    # Trace loader reads sample_traces from eval_*.json and matches
    # model_short / model_name / format in multi-model runs
    tdir = tmp_path / "trace-run"
    tdir.mkdir()
    (tdir / "eval_gsm8k_model-a_remote.json").write_text(
        json.dumps(
            {
                "eval_name": "gsm8k",
                "model_short": "model-a",
                "model_name": "org/model-a",
                "format": "remote",
                "sample_traces": [
                    {
                        "is_correct": True,
                        "gold_answer": "42-A",
                        "response_text": "#### 42-A",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (tdir / "eval_gsm8k_model-b_remote.json").write_text(
        json.dumps(
            {
                "eval_name": "gsm8k",
                "model_short": "model-b",
                "model_name": "org/model-b",
                "format": "remote",
                "sample_traces": [
                    {
                        "is_correct": False,
                        "gold_answer": "42-B-remote",
                        "response_text": "#### 0",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (tdir / "eval_gsm8k_model-b_hf.json").write_text(
        json.dumps(
            {
                "eval_name": "gsm8k",
                "model_short": "model-b",
                "model_name": "org/model-b",
                "format": "hf",
                "sample_traces": [
                    {
                        "is_correct": True,
                        "gold_answer": "42-B-hf",
                        "response_text": "#### 42-B-hf",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    traces = load_suite_traces(tdir, "gsm8k")
    assert len(traces) == 1
    assert traces[0]["gold_answer"] == "42-A"

    traces_b_remote = load_suite_traces(
        tdir, "gsm8k", model="model-b", format="remote"
    )
    assert len(traces_b_remote) == 1
    assert traces_b_remote[0]["gold_answer"] == "42-B-remote"

    traces_b_hf = load_suite_traces(
        tdir, "gsm8k", model="org/model-b", format="hf"
    )
    assert len(traces_b_hf) == 1
    assert traces_b_hf[0]["gold_answer"] == "42-B-hf"

    # Non-matching model does not fall back to Model A's traces
    assert (
        load_suite_traces(tdir, "gsm8k", model="model-c", format="remote")
        == []
    )

    # Path traversal is rejected by canonical validate_run_id
    try:
        delete_run(tmp_path, "../escape")
        raise AssertionError("expected ValueError on traversal")
    except ValueError:
        pass


def _perf_record(btype: str, **fields) -> dict:
    return {
        "benchmark_type": btype,
        "model_short": "m",
        "format": "hf",
        "status": "completed",
        **fields,
    }


def _serving(batch, tok_s: float, ttft: float, **fields) -> dict:
    return _perf_record(
        **{"btype": "serving", **fields},
        batch_size=batch,
        output_throughput_mean=tok_s,
        output_token_throughput=tok_s,
        median_ttft_ms=ttft,
    )


def _throughput(tok_s: float, length=128, **fields) -> dict:
    return _perf_record(
        **{"btype": "throughput", **fields},
        batch_size="N/A",
        input_length=length,
        output_length=512,
        output_tokens_per_second_mean=tok_s,
    )


def _compare_perf(root: Path, first: list, second: list) -> dict:
    for name, models in (("run-1", first), ("run-2", second)):
        _write_run(root, name, {"models": models})
    runs = sorted(scan_runs(root), key=lambda r: r.run_id)
    rows = compare_runs(runs)
    by_label = {row.label: row.delta for row in rows}
    assert len(by_label) == len(rows)
    return by_label


def test_serving_runs_are_compared_batch_by_batch(tmp_path):
    """Only the last batch size was compared, and the others were dropped."""
    first = [_serving(1, 100.0, 50.0), _serving(8, 700.0, 80.0),
             _serving(32, 1500.0, 300.0)]
    # Listed in another order, without batch 8 and with a new batch size.
    second = [_serving(64, 1900.0, 700.0), _serving(32, 1600.0, 290.0),
              _serving(1, 50.0, 100.0)]
    assert _compare_perf(tmp_path, first, second) == {
        "serving:throughput (batch 1)": -50.0,
        "serving:ttft_p50 (batch 1)": 50.0,
        "serving:throughput (batch 8)": None,
        "serving:ttft_p50 (batch 8)": None,
        "serving:throughput (batch 32)": 100.0,
        "serving:ttft_p50 (batch 32)": -10.0,
        "serving:throughput (batch 64)": None,
        "serving:ttft_p50 (batch 64)": None,
    }


def test_offline_throughput_is_shown_length_by_length(tmp_path):
    first = [_throughput(5000.0), _throughput(900.0, 8192)]
    second = [_throughput(2500.0), _throughput(950.0, 8192)]
    assert _compare_perf(tmp_path, first, second) == {
        "throughput:throughput (in128 / out512)": -2500.0,
        "throughput:throughput (in8192 / out512)": 50.0,
    }
    run = scan_runs(tmp_path)[0]
    assert {s.metric_label for s in run.scores} == {"tok/s"}
    assert run.mode == "perf"


def test_one_iteration_throughput_has_no_mean_field(tmp_path):
    record = _throughput(0.0)
    del record["output_tokens_per_second_mean"]
    record["output_tokens_per_second"] = 42.0
    _write_run(tmp_path, "run-1", {"models": [record]})
    [score] = scan_runs(tmp_path)[0].scores
    assert (score.score, score.config) == (42.0, "in128 / out512")


def test_multimodal_and_campaign_results_keep_their_own_rows(tmp_path):
    """A multimodal length is the nominal one: the measured one can differ."""
    image = {"btype": "throughput_multimodal", "input_length_nominal": 128}
    first = [
        _serving(1, 10.0, 5.0, campaign="mixed"),
        _serving(1, 20.0, 6.0, campaign="mixed", btype="serving_multimodal"),
        _throughput(30.0, campaign="mixed"),
        _throughput(40.0, 1152, campaign="mixed", **image),
    ]
    second = [
        _serving(1, 11.0, 5.0, campaign="mixed"),
        _serving(1, 22.0, 6.0, campaign="mixed", btype="serving_multimodal"),
        _throughput(33.0, campaign="mixed"),
        _throughput(44.0, 1160, campaign="mixed", **image),
    ]
    deltas = _compare_perf(tmp_path, first, second)
    assert {k: v for k, v in deltas.items() if "ttft" not in k} == {
        "mixed:throughput (batch 1)": 1.0,
        "mixed serving_multimodal:throughput (batch 1)": 2.0,
        "mixed throughput:throughput (in128 / out512)": 3.0,
        "mixed throughput_multimodal:throughput (in128 / out512)": 4.0,
    }


def test_averaged_serving_latencies_are_read(tmp_path):
    """Serving without raw samples saves the latencies as *_mean only."""
    record = _serving(1, 10.0, 0.0)
    del record["median_ttft_ms"]
    record.update(median_ttft_ms_mean=51.0, median_tpot_ms_mean=7.0)
    _write_run(tmp_path, "run-1", {"models": [record]})
    scores = {s.suite: s.score for s in scan_runs(tmp_path)[0].scores}
    assert scores == {
        "serving:throughput": 10.0,
        "serving:ttft_p50": 51.0,
        "serving:tpot_p50": 7.0,
    }


def test_speed_results_are_labelled_in_markdown_and_not_rerun_as_evals(
    tmp_path,
):
    from gbench.tui.data import (
        format_compare_markdown,
        format_run_markdown,
        spec_dict_from_run,
    )

    evals = {
        "benchmark_type": "eval", "eval_name": "gsm8k", "model_short": "m",
        "format": "hf", "status": "success", "accuracy": 80.0,
    }
    models = [evals, _serving(8, 700.0, 80.0), _throughput(5000.0)]
    for name in ("run-1", "run-2"):
        _write_run(
            tmp_path, name, {"models": models}, metadata={"mode": "evals"}
        )
    runs = scan_runs(tmp_path)
    labels = ("| `gsm8k` |", "| `serving:throughput (batch 8)` |",
              "| `throughput:throughput (in128 / out512)` |")
    for text in (
        format_run_markdown(runs[0]),
        format_compare_markdown(runs, compare_runs(runs)),
    ):
        assert all(label in text for label in labels)
    assert spec_dict_from_run(runs[0])["evals"] == ["gsm8k"]


def test_parse_preflight_output_guidance_and_docker_builds(
    tmp_path: Path,
) -> None:
    from gbench.tui.data import parse_preflight_output

    # 1. Bridge-only failure for a standard HTTP suite -> ready to run
    gsm_out = (
        "PREFLIGHT: 4 PASS, 1 FAIL (1 suites, 4 global checks, 0 s)\n"
        "  check                             result  reason\n"
        "  --------------------------------  ------  " + "-" * 40 + "\n"
        "  disk free                         PASS    302 GB free\n"
        "  docker daemon                     PASS    server 29.10.2\n"
        "  endpoint from this host           PASS    serves model-a\n"
        "  endpoint from a bridge container  FAIL    no local image\n"
        "  gsm8k                             PASS\n"
    )
    summary = parse_preflight_output(
        gsm_out,
        selected_suites=[{"name": "gsm8k", "requires_image": False}],
        repo_root=tmp_path,
    )
    assert summary is not None
    assert summary.bridge_only_non_docker is True
    assert summary.build_actions == []
    assert any("Ready to run" in msg for _, msg in summary.guidance)

    # 2. Missing local Docker images -> extracts runnable canonical commands
    (tmp_path / "docker").mkdir()
    (tmp_path / "docker" / "bigcodebench.Dockerfile").write_text(
        "FROM scratch"
    )
    (tmp_path / "gbench" / "docker").mkdir(parents=True)
    (tmp_path / "gbench" / "docker" / "swebench_v5.Dockerfile").write_text(
        "FROM scratch"
    )
    docker_out = (
        "PREFLIGHT: 3 PASS, 3 FAIL (2 suites, 4 global checks, 1 s)\n"
        "  check                             result  reason\n"
        "  --------------------------------  ------  " + "-" * 40 + "\n"
        "  disk free                         PASS    302 GB free\n"
        "  docker daemon                     PASS    server 29.10.2\n"
        "  endpoint from this host           PASS    serves qwen\n"
        "  endpoint from a bridge container  FAIL    no local image\n"
        "  bigcodebench                      FAIL    image "
        "'gbench-bigcodebench:09dd993f' not found. Build the harness image "
        "LOCALLY: docker build -t gbench-bigcodebench:09dd993f -f "
        "docker/bigcodebench.Dockerfile docker See docs/evals/bcb.md.\n"
        "  swe_bench_multilingual            FAIL    Build LOCALLY: "
        "docker build -t gbench-swebench-v5:5.0.2 -f "
        "gbench/docker/swebench_v5.Dockerfile gbench/docker\n"
    )
    summary2 = parse_preflight_output(
        docker_out,
        selected_suites=[
            {"name": "bigcodebench", "requires_image": True},
            {"name": "swe_bench_multilingual", "requires_image": True},
        ],
        repo_root=tmp_path,
    )
    assert summary2 is not None
    assert summary2.bridge_only_non_docker is False
    assert len(summary2.build_actions) == 2
    assert all(a.runnable for a in summary2.build_actions)
    assert summary2.build_actions[0].argv == [
        "docker",
        "build",
        "-t",
        "gbench-bigcodebench:09dd993f",
        "-f",
        "docker/bigcodebench.Dockerfile",
        "docker",
    ]
    assert summary2.build_actions[1].argv == [
        "docker",
        "build",
        "-t",
        "gbench-swebench-v5:5.0.2",
        "-f",
        "gbench/docker/swebench_v5.Dockerfile",
        "gbench/docker",
    ]

    # 3. Placeholder absolute path and piped builds are never auto-runnable
    unsafe_out = (
        "PREFLIGHT: 1 PASS, 2 FAIL (2 suites, 1 global checks, 0 s)\n"
        "  livebench  FAIL  docker build -t gbench-lb:1 -f "
        "docker/bigcodebench.Dockerfile /path/to/LiveBench\n"
        "  multipl_e  FAIL  docker build -t gbench-me:1 -f "
        "docker/bigcodebench.Dockerfile docker && "
        "docker run --rm gbench-me:1 | docker build -t gbench-me:final -\n"
    )
    summary3 = parse_preflight_output(unsafe_out, repo_root=tmp_path)
    assert summary3 is not None
    assert len(summary3.build_actions) == 2
    assert all(not a.runnable for a in summary3.build_actions)

    # 4. Dry-run / generic text returns None
    assert parse_preflight_output("DRY RUN: would run gsm8k") is None


def test_arm64_auto_amd64_detection_and_failure_summaries(
    tmp_path: Path,
) -> None:
    from gbench.tui.data import (
        default_repo_root,
        dockerfile_requires_amd64,
        load_run_failure_summaries,
        parse_preflight_output,
    )

    # Real repo Dockerfiles: x86-only (pins / Ubuntu archive mirror) vs native
    repo = default_repo_root()
    assert dockerfile_requires_amd64(
        repo / "docker" / "bigcodebench.Dockerfile", repo / "docker"
    )
    assert dockerfile_requires_amd64(
        repo / "gbench" / "docker" / "terminal_bench.Dockerfile",
        repo / "gbench" / "docker",
    )
    assert dockerfile_requires_amd64(
        repo / "gbench" / "docker" / "swe_bench_live.Dockerfile",
        repo / "gbench" / "docker",
    )
    assert not dockerfile_requires_amd64(
        repo / "docker" / "aider_polyglot.Dockerfile", repo / "docker"
    )
    assert not dockerfile_requires_amd64(
        repo / "gbench" / "docker" / "mobilegym.Dockerfile",
        repo / "gbench" / "docker",
    )

    # On arm64, preflight auto-adds --platform linux/amd64 for bigcodebench
    preflight_out = (
        "PREFLIGHT: 1 PASS, 1 FAIL (1 suites, 1 global checks, 0 s)\n"
        "  disk free     PASS  302 GB free\n"
        "  bigcodebench  FAIL  Build LOCALLY: "
        "docker build -t gbench-bigcodebench:09dd993f "
        "-f docker/bigcodebench.Dockerfile docker\n"
    )
    arm_summary = parse_preflight_output(
        preflight_out, repo_root=repo, arch="arm64"
    )
    assert arm_summary is not None
    assert arm_summary.build_actions[0].platform == "linux/amd64"
    assert "--platform" in arm_summary.build_actions[0].argv
    assert any("ARM64" in msg for _, msg in arm_summary.guidance)

    # On x86_64, no --platform override is injected
    x86_summary = parse_preflight_output(
        preflight_out, repo_root=repo, arch="x86_64"
    )
    assert x86_summary is not None
    assert x86_summary.build_actions[0].platform is None
    assert "--platform" not in x86_summary.build_actions[0].argv

    # Failure summary loader reads summary.json safely
    rdir = tmp_path / "run-fail"
    rdir.mkdir()
    (rdir / "summary.json").write_text(
        json.dumps(
            {
                "failures": [
                    {
                        "eval_name": "bigcodebench",
                        "error": "[INFRA REQUIRED] image not found\nline 2",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    causes = load_run_failure_summaries(tmp_path, "run-fail")
    assert causes == ["bigcodebench: [INFRA REQUIRED] image not found"]
    assert load_run_failure_summaries(tmp_path, "../escape") == []


def test_repo_root_prefs_markdown_and_spec_from_run(tmp_path: Path) -> None:
    from gbench.tui.data import (
        PreferencesStore,
        RunRecord,
        SuiteScore,
        format_compare_markdown,
        format_run_markdown,
        spec_dict_from_run,
    )
    from gbench.tui.preflight import default_repo_root

    # Unrelated cwd with only docker/ (or pyproject.toml + docker/ without
    # gbench/) is not treated as a gbench checkout
    unrelated_docker = tmp_path / "unrelated"
    (unrelated_docker / "docker").mkdir(parents=True)
    assert default_repo_root(cwd=unrelated_docker) != unrelated_docker.resolve()

    unrelated_py = tmp_path / "other-py-proj"
    (unrelated_py / "docker").mkdir(parents=True)
    (unrelated_py / "pyproject.toml").write_text("[project]\nname='other'\n")
    assert default_repo_root(cwd=unrelated_py) != unrelated_py.resolve()

    # Valid gbench checkout (pyproject.toml + gbench/ + docker/ or gbench/docker/)
    checkout = tmp_path / "checkout"
    (checkout / "docker").mkdir(parents=True)
    (checkout / "gbench").mkdir(parents=True)
    (checkout / "pyproject.toml").write_text("[project]\nname='gbench'\n")
    assert default_repo_root(cwd=checkout) == checkout.resolve()

    checkout_pkg_docker = tmp_path / "checkout-pkg-docker"
    (checkout_pkg_docker / "gbench" / "docker").mkdir(parents=True)
    (checkout_pkg_docker / "pyproject.toml").write_text(
        "[project]\nname='gbench'\n"
    )
    assert (
        default_repo_root(cwd=checkout_pkg_docker)
        == checkout_pkg_docker.resolve()
    )

    empty = tmp_path / "empty"
    empty.mkdir()
    assert default_repo_root(cwd=empty) != empty.resolve()

    # PreferencesStore persists theme & last draft cleanly
    prefs = PreferencesStore(tmp_path / "cfg" / "prefs.json")
    assert prefs.get_theme() is None
    prefs.set_theme("light")
    assert prefs.get_theme() == "light"
    assert prefs.get_last_draft() is None
    prefs.set_last_draft({"mode": "evals", "models": ["qwen4"]})
    assert prefs.get_last_draft() == {"mode": "evals", "models": ["qwen4"]}

    # ConfigStore persists named run configs cleanly
    from gbench.tui.data import ConfigStore, SavedConfig

    cstore = ConfigStore(tmp_path / "cfg" / "configs.json")
    assert cstore.load() == []
    cstore.upsert(SavedConfig(name="qwen-code", spec={"mode": "evals"}))
    assert [c.name for c in cstore.load()] == ["qwen-code"]
    cstore.remove("qwen-code")
    assert cstore.load() == []

    # Markdown export & spec extraction from RunRecord
    r1 = RunRecord(
        run_id="r1",
        path=tmp_path / "r1",
        mode="evals",
        models=["model-a"],
        status="success",
        total_configs=1,
        successful_configs=1,
        scores=[
            SuiteScore(
                suite="gsm8k",
                model="model-a",
                status="success",
                score=82.5,
                questions=10,
                correct=8,
                duration_s=12.3,
            )
        ],
        metadata={
            "args": {
                "remote_endpoint": "http://127.0.0.1:8000/v1",
                "tokenizer": "org/tok",
                "eval_limit": 10,
                "eval_thinking": True,
            }
        },
    )
    r2 = RunRecord(
        run_id="r2",
        path=tmp_path / "r2",
        mode="evals",
        models=["model-b"],
        status="success",
        scores=[
            SuiteScore(
                suite="gsm8k",
                model="model-b",
                status="success",
                score=90.0,
            )
        ],
    )
    spec_dict = spec_dict_from_run(r1)
    assert spec_dict["mode"] == "evals"
    assert spec_dict["models"] == ["model-a"]
    assert spec_dict["evals"] == ["gsm8k"]
    assert spec_dict["remote_endpoint"] == "http://127.0.0.1:8000/v1"
    assert spec_dict["eval_limit"] == 10
    assert spec_dict["eval_thinking"] is True

    # Canonical gbench metadata.json (model_metadata + serve_settings) +
    # summary.json (run_shape) are also extracted accurately
    r_canon = RunRecord(
        run_id="r-canon",
        path=tmp_path / "r-canon",
        mode="evals",
        models=["Qwen4-35B-A3B-GGUF:UD-Q4_K_M"],
        status="failed",
        scores=[SuiteScore(suite="bigcodebench", status="error")],
        metadata={
            "model_metadata": [
                {
                    "id": "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
                    "metadata_source": "tokenizer",
                    "metadata_origin": "Qwen/Qwen4-35B-A3B",
                }
            ],
            "serve_settings": {
                "tool_call_parser": "hermes",
                "reasoning_parser": "qwen3",
            },
        },
        summary={
            "failures": [
                {
                    "eval_name": "bigcodebench",
                    "run_shape": {
                        "eval_limit": 5,
                        "max_output_tokens": 16000,
                        "temperature": 1.0,
                        "thinking": True,
                    },
                }
            ]
        },
    )
    cspec = spec_dict_from_run(r_canon)
    assert cspec["models"] == ["unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M"]
    assert cspec["tokenizer"] == "Qwen/Qwen4-35B-A3B"
    assert cspec["max_output_tokens"] == 16000
    assert cspec["eval_limit"] == 5
    assert cspec["temperature"] == 1.0
    assert cspec["eval_thinking"] is True
    assert cspec["tool_call_parser"] == "hermes"
    assert cspec["reasoning_parser"] == "qwen3"

    md_single = format_run_markdown(r1)
    assert "### gBench Run `r1`" in md_single
    assert "`gsm8k`" in md_single
    assert "82.5%" in md_single

    comp = compare_runs([r1, r2])
    md_cmp = format_compare_markdown(
        [r1, r2],
        comp,
        {"gsm8k": {"comparable": True, "verdict": "B higher", "p_holm": 0.01}},
    )
    assert "### gBench Comparison: `r1` vs `r2`" in md_cmp
    assert "+7.5" in md_cmp
    assert "B higher (p=0.010)" in md_cmp


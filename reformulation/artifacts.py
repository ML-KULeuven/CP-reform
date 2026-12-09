"""Write the files of a run folder.

A run folder is `<logs root>/<experiment>/<problem>/<strategy label>/run_NN/`:

    config.json, problem_assets.json, run_status.json
    selection_plan.json, selected_{train,val,test}_instances.json
    baseline_{train,val,test}_reference_{summary,instances}.json, baseline_summary.json
    prompts/, llm/, candidates/, evaluations/    one set of files per iteration
    val_evaluations/, test_evaluations/          one evaluation per evaluated model
    train_summary.json, val_summary.json, test_summary.json
"""

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import ExperimentConfig
from .types import (
    CandidateAnswer,
    EvaluationSummary,
    HistoryItem,
    InstanceRecord,
    LLMExchange,
    ManagedContext,
    SelectionPlan,
)
from .utils import relative_to_repo, resolve_path, to_jsonable, write_json, write_text


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def run_group_dir(config: ExperimentConfig) -> Path:
    """The folder that holds the run_NN folders of a configuration."""
    base_dir = (
        resolve_path(config.logging.root_dir) / config.problem.experiment_name / Path(config.problem.problem_dir).name
    )
    label = str(config.logging.run_group_label or "").strip().replace("\\", "/")
    label = "__".join(part for part in label.split("/") if part)
    label = re.sub(r"[^A-Za-z0-9._+-]+", "_", label).strip("._-")
    return base_dir / label if label else base_dir


class RunArtifacts:
    def __init__(self, run_dir: Path, config: ExperimentConfig):
        self.run_dir = run_dir
        self.config = config

    @classmethod
    def create(cls, config: ExperimentConfig) -> "RunArtifacts":
        """Claim the next free run_NN folder. mkdir fails if another process took it."""
        base_dir = run_group_dir(config)
        base_dir.mkdir(parents=True, exist_ok=True)
        for run_index in range(1, 10_000):
            run_dir = base_dir / f"run_{run_index:02d}"
            try:
                run_dir.mkdir(exist_ok=False)
            except FileExistsError:
                continue
            return cls(run_dir, config)
        raise RuntimeError(f"Could not allocate a run folder under {base_dir}")

    def run_relative(self, path: Path | str | None) -> str:
        if not path:
            return ""
        return Path(path).resolve().relative_to(self.run_dir.resolve()).as_posix()

    def save_json(self, name: str, payload: Any) -> Path:
        path = self.run_dir / name
        write_json(path, payload)
        return path

    def save_run_status(self, state: str, started_at: str, **fields: Any) -> None:
        """`state` is "running", "completed" or "failed"."""
        status = {
            "state": state,
            "started_at": started_at,
            "ended_at": None,
            "error_type": None,
            "error_message": None,
            "traceback": None,
            "stopped_early_reason": None,
            "train_summary_path": None,
            "current_phase": None,
            "current_iteration": None,
            "phase_detail": None,
            "run_dir": str(self.run_dir),
            "run_dir_relative": relative_to_repo(self.run_dir),
        }
        self.save_json("run_status.json", {**status, **fields})

    def save_selection_plan(self, plan: SelectionPlan) -> dict[str, str]:
        def rows(instances: list[InstanceRecord]) -> list[dict[str, Any]]:
            return [{**item.raw_row, "selection_bin_index": item.selection_bin_index} for item in instances]

        full_plan = self.config.logging.save_full_selection_plan
        paths = {
            "train_path": self.save_json("selected_train_instances.json", rows(plan.train_instances)),
            "test_path": self.save_json("selected_test_instances.json", rows(plan.test_instances)),
            "val_path": self.save_json("selected_val_instances.json", rows(plan.val_instances)),
            "plan_path": self.save_json("selection_plan.json", plan if full_plan else compact_selection_plan(plan)),
        }
        return {key: self.run_relative(path) for key, path in paths.items()}

    def save_evaluation(self, name: str, summary: EvaluationSummary) -> dict[str, str]:
        """Write `<name>_summary.json` and `<name>_instances.json`; return their run-relative paths."""
        summary_path = self.save_json(f"{name}_summary.json", summary)
        instances_path = self.save_json(f"{name}_instances.json", summary.per_instance)
        return {
            "summary_path": self.run_relative(summary_path),
            "instances_path": self.run_relative(instances_path),
        }

    def save_prompt(self, iteration: int, messages: list[dict[str, str]], rendered: str, suffix: str = "") -> dict[str, str]:
        stem = f"prompts/iter_{iteration:03d}_{suffix}_" if suffix else f"prompts/iter_{iteration:03d}_"
        paths = {"messages_path": "", "rendered_path": ""}
        if self.config.logging.save_prompt_messages:
            paths["messages_path"] = self.run_relative(self.save_json(f"{stem}messages.json", messages))
        if self.config.logging.save_rendered_prompts:
            write_text(self.run_dir / f"{stem}prompt.txt", rendered)
            paths["rendered_path"] = f"{stem}prompt.txt"
        return paths

    def save_llm_exchange(self, iteration: int, exchange: LLMExchange, suffix: str = "exchange") -> dict[str, Path | None]:
        """Write the exchange without the prompt, which `prompts/` already holds."""
        logging_cfg = self.config.logging
        payload = to_jsonable(exchange)
        if not logging_cfg.embed_raw_payload_in_exchange:
            payload.pop("raw_payload", None)
        if not logging_cfg.embed_prompt_messages_in_exchange:
            payload.pop("messages", None)
            for key in ("requested_params", "effective_params"):
                if isinstance(payload.get(key), dict):
                    payload[key].pop("messages", None)
        exchange_path = self.save_json(f"llm/iter_{iteration:03d}_{suffix}.json", payload)
        raw_path = None
        if logging_cfg.save_raw_payloads:
            raw_name = "raw" if suffix == "exchange" else f"{suffix}_raw"
            raw_path = self.save_json(f"llm_raw/iter_{iteration:03d}_{raw_name}.json", exchange.raw_payload)
        return {"exchange_path": exchange_path, "raw_path": raw_path}

    def save_candidate(self, iteration: int, answer: CandidateAnswer) -> dict[str, Path | None]:
        code_path = None
        if answer.code_block:
            code_path = self.run_dir / "candidates" / f"iter_{iteration:03d}_{answer.model_id}.py"
            write_text(code_path, answer.code_block)
        metadata_path = self.save_json(
            f"candidates/iter_{iteration:03d}_candidate.json",
            {
                "parse_status": answer.parse_status,
                "parse_error": answer.parse_error,
                "model_id": answer.model_id,
                "reasoning_text": answer.reasoning_text,
                "reasoning_source": answer.reasoning_source,
                "final_text": answer.final_text,
                "candidate_code_path": str(code_path) if code_path else None,
            },
        )
        return {"metadata_path": metadata_path, "candidate_code_path": code_path}

    def save_context_snapshot(self, iteration: int, history: list[HistoryItem], context: ManagedContext) -> dict[str, str]:
        if not self.config.logging.save_context_snapshots:
            return {"history_path": "", "managed_context_path": ""}
        history_path = self.save_json(f"context/iter_{iteration:03d}_history.json", history)
        context_path = self.save_json(f"context/iter_{iteration:03d}_managed_context.json", context)
        return {
            "history_path": self.run_relative(history_path),
            "managed_context_path": self.run_relative(context_path),
        }


def instance_reference(item: InstanceRecord) -> dict[str, Any]:
    return {
        "instance_id": item.instance_id,
        "source_entry_name": item.source_entry_name,
        "baseline_time_s": item.baseline_time_s,
        "selection_bin_index": item.selection_bin_index,
    }


def compact_selection_plan(plan: SelectionPlan) -> dict[str, Any]:
    return {
        "selection_plan_format": "compact_v1",
        "requested_train_count": plan.requested_train_count,
        "actual_train_count": plan.actual_train_count,
        "actual_test_count": plan.actual_test_count,
        "actual_val_count": plan.actual_val_count,
        "total_available_instances": plan.total_available_instances,
        "raw_total_available_instances": plan.raw_total_available_instances,
        "min_baseline_time_s": plan.min_baseline_time_s,
        "max_baseline_time_s": plan.max_baseline_time_s,
        "split_strategy": plan.split_strategy,
        "selection_seed": plan.selection_seed,
        "id_region_count": plan.id_region_count,
        "supports_full_pairing": plan.supports_full_pairing,
        "unassigned_count": len(plan.unassigned_instances),
        "train_instances": [instance_reference(item) for item in plan.train_instances],
        "test_instances": [instance_reference(item) for item in plan.test_instances],
        "val_instances": [instance_reference(item) for item in plan.val_instances],
    }

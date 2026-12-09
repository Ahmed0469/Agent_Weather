"""LangGraph pipeline that backfills historical features before training models."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, StateGraph

REPO_ROOT = Path(__file__).resolve().parents[2]


class TrainingPipelineState(TypedDict, total=False):
    history_backfill_completed: bool
    training_completed: bool


def history_backfill_node(_state: TrainingPipelineState) -> TrainingPipelineState:
    """Run the historical feature backfill script."""
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "src" / "feature_pipeline" / "history_backfill.py"),
        ],
        cwd=REPO_ROOT,
        check=True,
    )
    return {"history_backfill_completed": True}


def train_models_node(_state: TrainingPipelineState) -> TrainingPipelineState:
    """Train models after the history backfill succeeds."""
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "src" / "model_training" / "train_models.py"),
        ],
        cwd=REPO_ROOT,
        check=True,
    )
    return {"training_completed": True}


def build_graph():
    workflow = StateGraph(TrainingPipelineState)
    workflow.add_node("history_backfill", history_backfill_node)
    workflow.add_node("train_models", train_models_node)
    workflow.set_entry_point("history_backfill")
    workflow.add_edge("history_backfill", "train_models")
    workflow.add_edge("train_models", END)
    return workflow.compile()


def run_pipeline() -> TrainingPipelineState:
    return build_graph().invoke({})


if __name__ == "__main__":
    run_pipeline()

"""Work page: listing the ALCE group tasks of the CVAT sandbox (read-only, mock client)."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from alce.annotation.v5_cvat import SandboxCvat, V5CvatSettings
from alce.annotation.v5_cvat_batch import batch_key, list_group_tasks, parse_group_task_name


@pytest.fixture
def settings() -> V5CvatSettings:
    return V5CvatSettings.from_configuration()


def group_name(settings: V5CvatSettings, key: str, decision: str, target: str) -> str:
    return f"{settings.batch_task_name_prefix}-{key}-{decision}-t{target}-v5-qc-protocol-1"


def test_group_task_name_round_trip(settings) -> None:
    key = batch_key(["b2", "b1"])
    parsed = parse_group_task_name(group_name(settings, key, "correction", "0.05"), settings)
    assert parsed == {
        "batch_key": key,
        "decision": "correction",
        "target": 0.05,
        "protocol_version": "v5-qc-protocol-1",
    }


@pytest.mark.parametrize(
    "name",
    [
        "ALCE-V5-MANUAL-TECHNICAL-TEST",
        "alce-v5qc-xyz-correction-t0.05-v5-qc-protocol-1",
        "alce-v5qc-0123456789-unknown_group-t0.05-v5-qc-protocol-1",
        "someone-elses-task",
        "",
    ],
)
def test_other_task_names_are_not_alce_work(settings, name) -> None:
    assert parse_group_task_name(name, settings) is None


class FakeTask:
    def __init__(self, task_id: int, name: str, job_states: list[str]) -> None:
        self.id, self.name, self.status, self.size = task_id, name, "annotation", 3
        self.assignee = SimpleNamespace(username="annotator")
        self.created_date = datetime(2026, 12, 1, tzinfo=UTC)
        self.updated_date = datetime(2026, 12, 2, tzinfo=UTC)
        self.job_states = job_states

    def get_jobs(self):
        return [
            SimpleNamespace(id=self.id * 10 + index, stage="annotation", state=state, assignee=None)
            for index, state in enumerate(self.job_states)
        ]


def sandbox_with(settings: V5CvatSettings, project_id: int, tasks: list[FakeTask]) -> SandboxCvat:
    project = SimpleNamespace(
        id=project_id, name=settings.sandbox_project_name, get_tasks=lambda: tasks
    )
    client = SimpleNamespace(
        projects=SimpleNamespace(list=lambda: [project]),
        api_map=SimpleNamespace(host="http://localhost:8080"),
    )
    return SandboxCvat(client, settings)


def test_lists_only_group_tasks_of_the_sandbox_with_real_job_progress(settings) -> None:
    key = batch_key(["a", "b", "c"])
    tasks = [
        FakeTask(95, group_name(settings, key, "correction", "0.05"), ["completed", "new"]),
        FakeTask(96, group_name(settings, key, "manual_annotation", "0.05"), ["in progress"]),
        FakeTask(97, "ALCE-V5-MANUAL-TECHNICAL-TEST", ["new"]),
        FakeTask(98, "unrelated task", ["completed"]),
    ]
    rows = list_group_tasks(sandbox_with(settings, settings.sandbox_project_id, tasks))
    assert [row["task_id"] for row in rows] == [96, 95]
    correction = rows[1]
    assert correction["decision"] == "correction" and correction["batch_key"] == key
    assert correction["jobs_completed"] == 1 and len(correction["jobs"]) == 2
    assert correction["frames"] == 3 and correction["url"] == "http://localhost:8080/tasks/95"
    assert correction["assignee"] == "annotator"
    assert correction["updated_date"] == "2026-12-02T00:00:00+00:00"


def test_a_project_with_another_id_is_never_listed(settings) -> None:
    key = batch_key(["a"])
    tasks = [FakeTask(1, group_name(settings, key, "correction", "0.05"), ["new"])]
    other_id = settings.sandbox_project_id + 1
    assert list_group_tasks(sandbox_with(settings, other_id, tasks)) == []

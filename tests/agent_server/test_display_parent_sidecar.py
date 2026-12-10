"""Comprehensive tests for display_parent.json sidecar storage and semantics."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr

from openhands.agent_server.api import add_domain_error_handler, create_app
from openhands.agent_server.config import Config, WebhookSpec
from openhands.agent_server.conversation_router import conversation_router
from openhands.agent_server.conversation_service import ConversationService
from openhands.agent_server.display_parent_storage import (
    DISPLAY_PARENT_FILENAME,
    MAX_DISPLAY_PARENT_BYTES,
    DisplayParentSidecar,
    display_parent_path,
    read_display_parent_sidecar,
    write_display_parent_sidecar,
)
from openhands.agent_server.models import (
    ConversationInfo,
    ConversationSortOrder,
    StartChildConversationRequest,
    StartConversationRequest,
    UpdateConversationRequest,
    trim_conversation_response_skills,
)
from openhands.agent_server.persistence import (
    PersistedProjects,
    ProjectItem,
    ServerStores,
)
from openhands.sdk import LLM, Agent, LocalWorkspace
from openhands.sdk.agent import ACPAgent
from openhands.sdk.context import AgentContext
from openhands.sdk.conversation.state import ConversationExecutionStatus
from openhands.sdk.credential import HttpVersionedCredentialBinding
from openhands.sdk.errors import NotFound, Unprocessable
from openhands.sdk.security.confirmation_policy import NeverConfirm
from openhands.sdk.skills import Skill
from tests.agent_server.conftest import install_test_context


def _make_agent(*, with_skills: bool = False) -> Agent:
    context = None
    if with_skills:
        context = AgentContext(
            skills=[Skill(name="demo", content="demo skill", trigger=None)]
        )
    return Agent(
        llm=LLM(model="gpt-4o", api_key=SecretStr("test-key"), usage_id="test-llm"),
        tools=[],
        agent_context=context,
    )


def _start_request(
    workspace_dir: Path,
    *,
    conversation_id=None,
    parent_conversation_id=None,
    title: str | None = None,
    tags: dict[str, str] | None = None,
    with_skills: bool = False,
    **extra,
) -> StartConversationRequest:
    kwargs: dict = {
        "agent": _make_agent(with_skills=with_skills),
        "workspace": LocalWorkspace(working_dir=str(workspace_dir)),
        "confirmation_policy": NeverConfirm(),
    }
    if conversation_id is not None:
        kwargs["conversation_id"] = conversation_id
    if parent_conversation_id is not None:
        kwargs["parent_conversation_id"] = parent_conversation_id
    if title is not None:
        kwargs["title"] = title
    if tags is not None:
        kwargs["tags"] = tags
    kwargs.update(extra)
    return StartConversationRequest(**kwargs)


def _make_local_app(conversations_dir: Path) -> FastAPI:
    config = Config(
        static_files_path=None,
        conversations_path=conversations_dir,
        session_api_keys=[],
    )
    return create_app(config)


def test_sidecar_write_and_read_roundtrip(tmp_path):
    conv_dir = tmp_path / uuid4().hex
    conv_dir.mkdir()
    parent_id = uuid4()
    ts = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)

    assert read_display_parent_sidecar(conv_dir) == DisplayParentSidecar(
        present=False, display_parent_conversation_id=None, updated_at=None
    )

    assert write_display_parent_sidecar(conv_dir, parent_id, updated_at=ts) is True
    assert list(conv_dir.iterdir()) == [display_parent_path(conv_dir)]
    assert read_display_parent_sidecar(conv_dir) == DisplayParentSidecar(
        present=True, display_parent_conversation_id=parent_id, updated_at=ts
    )

    assert write_display_parent_sidecar(conv_dir, None) is True
    assert read_display_parent_sidecar(conv_dir) == DisplayParentSidecar(
        present=True, display_parent_conversation_id=None, updated_at=None
    )


def test_sidecar_atomic_write_replaces_existing_symlink(tmp_path):
    conv_dir = tmp_path / uuid4().hex
    conv_dir.mkdir()
    secret_file = tmp_path / "host_secret.txt"
    secret_file.write_text("do-not-overwrite")
    sidecar = display_parent_path(conv_dir)
    sidecar.symlink_to(secret_file)

    assert read_display_parent_sidecar(conv_dir).present is False

    parent_id = uuid4()
    assert write_display_parent_sidecar(conv_dir, parent_id) is True
    assert not sidecar.is_symlink()
    assert secret_file.read_text() == "do-not-overwrite"
    assert (
        read_display_parent_sidecar(conv_dir).display_parent_conversation_id
        == parent_id
    )


def test_sidecar_refuses_symlinked_conversation_dir(tmp_path):
    target_dir = tmp_path / "real"
    target_dir.mkdir()
    parent_id = uuid4()
    write_display_parent_sidecar(target_dir, parent_id)

    link_dir = tmp_path / uuid4().hex
    link_dir.symlink_to(target_dir)

    assert read_display_parent_sidecar(link_dir).present is False
    assert write_display_parent_sidecar(link_dir, uuid4()) is False
    assert (
        read_display_parent_sidecar(target_dir).display_parent_conversation_id
        == parent_id
    )


def test_sidecar_missing_dir_returns_false(tmp_path):
    missing = tmp_path / "does_not_exist"
    assert write_display_parent_sidecar(missing, None) is False
    assert read_display_parent_sidecar(missing).present is False


@pytest.mark.parametrize(
    "raw_bytes",
    [
        b"{not-json",
        b"\xff\xfe\xfd",
        b"[]",
        b"{}",
        json.dumps({"display_parent_conversation_id": 12345}).encode(),
        json.dumps({"display_parent_conversation_id": "not-a-uuid"}).encode(),
        json.dumps(
            {"display_parent_conversation_id": None, "updated_at": 123}
        ).encode(),
        json.dumps(
            {"display_parent_conversation_id": None, "updated_at": "bad-date"}
        ).encode(),
        b"x" * (MAX_DISPLAY_PARENT_BYTES + 1),
        json.dumps(
            {
                "display_parent_conversation_id": None,
                "pad": "a" * MAX_DISPLAY_PARENT_BYTES,
            }
        ).encode(),
    ],
)
def test_sidecar_corrupt_or_oversized_falls_back_to_absent(tmp_path, raw_bytes):
    conv_dir = tmp_path / uuid4().hex
    conv_dir.mkdir()
    display_parent_path(conv_dir).write_bytes(raw_bytes)

    sidecar = read_display_parent_sidecar(conv_dir)
    assert sidecar.present is False
    assert sidecar.display_parent_conversation_id is None
    assert sidecar.updated_at is None


@pytest.mark.asyncio
async def test_corrupt_sidecar_does_not_break_catalog_load(tmp_path):
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    conversations_dir = tmp_path / "conversations"

    async with ConversationService(conversations_dir=conversations_dir) as svc:
        info, _ = await svc.start_conversation(_start_request(workspace_dir))
        conv_id = info.id

    sidecar_file = conversations_dir / conv_id.hex / DISPLAY_PARENT_FILENAME
    sidecar_file.write_text("{corrupt-json")

    async with ConversationService(conversations_dir=conversations_dir) as restarted:
        page = await restarted.search_conversations()
        assert page.broken_items == []
        assert [item.id for item in page.items] == [conv_id]
        dumped = page.items[0].model_dump(mode="json")
        assert "display_parent_conversation_id" not in dumped


def test_tristate_serialization_model_copy_and_fastapi(tmp_path):
    now = datetime.now(UTC)
    agent = _make_agent(with_skills=True)
    ws = LocalWorkspace(working_dir=str(tmp_path))
    parent_id = uuid4()

    legacy = ConversationInfo(
        id=uuid4(),
        agent=agent,
        workspace=ws,
        execution_status=ConversationExecutionStatus.IDLE,
        created_at=now,
        updated_at=now,
    )
    assert "display_parent_conversation_id" not in legacy.model_dump(mode="json")
    assert "display_parent_conversation_id" not in json.loads(legacy.model_dump_json())
    assert "parent_conversation_id" in legacy.model_dump(mode="json")
    assert legacy.model_dump(mode="json")["parent_conversation_id"] is None

    copied_legacy = legacy.model_copy(update={"title": "copied"})
    assert "display_parent_conversation_id" not in copied_legacy.model_dump(mode="json")
    trimmed_legacy = trim_conversation_response_skills(copied_legacy)
    assert "display_parent_conversation_id" not in trimmed_legacy.model_dump(
        mode="json"
    )

    explicit_null = ConversationInfo(
        id=uuid4(),
        agent=agent,
        workspace=ws,
        execution_status=ConversationExecutionStatus.IDLE,
        created_at=now,
        updated_at=now,
        display_parent_conversation_id=None,
    )
    assert (
        explicit_null.model_dump(mode="json")["display_parent_conversation_id"] is None
    )
    assert "display_parent_conversation_id" in json.loads(
        explicit_null.model_dump_json()
    )
    copied_null = trim_conversation_response_skills(
        explicit_null.model_copy(update={"title": "copied"})
    )
    assert "display_parent_conversation_id" in copied_null.model_dump(mode="json")
    assert copied_null.model_dump(mode="json")["display_parent_conversation_id"] is None

    explicit_uuid = ConversationInfo(
        id=uuid4(),
        agent=agent,
        workspace=ws,
        execution_status=ConversationExecutionStatus.IDLE,
        created_at=now,
        updated_at=now,
        display_parent_conversation_id=parent_id,
    )
    assert explicit_uuid.model_dump(mode="json")[
        "display_parent_conversation_id"
    ] == str(parent_id)
    copied_uuid = trim_conversation_response_skills(
        explicit_uuid.model_copy(update={"title": "copied"})
    )
    assert copied_uuid.model_dump(mode="json")["display_parent_conversation_id"] == str(
        parent_id
    )

    app = FastAPI()
    add_domain_error_handler(app)
    app.include_router(conversation_router, prefix="/api")
    svc = AsyncMock(spec=ConversationService)
    items = {
        legacy.id: legacy,
        explicit_null.id: explicit_null,
        explicit_uuid.id: explicit_uuid,
    }
    svc.get_conversation.side_effect = lambda cid: items.get(cid)
    install_test_context(app, Config(static_files_path=None), conversation_service=svc)

    with TestClient(app) as client:
        r_legacy = client.get(f"/api/conversations/{legacy.id}").json()
        r_null = client.get(f"/api/conversations/{explicit_null.id}").json()
        r_uuid = client.get(f"/api/conversations/{explicit_uuid.id}").json()

    assert "display_parent_conversation_id" not in r_legacy
    assert (
        "parent_conversation_id" in r_legacy
        and r_legacy["parent_conversation_id"] is None
    )
    assert "display_parent_conversation_id" in r_null
    assert r_null["display_parent_conversation_id"] is None
    assert r_uuid["display_parent_conversation_id"] == str(parent_id)


def test_create_routes_tristate_and_validation(tmp_path):
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    conversations_dir = tmp_path / "conversations"
    app = _make_local_app(conversations_dir)

    with TestClient(app) as client:
        p_resp = client.post(
            "/api/conversations",
            json={
                "agent": {
                    "kind": "Agent",
                    "llm": {"model": "gpt-4o", "usage_id": "t"},
                },
                "workspace": {
                    "kind": "LocalWorkspace",
                    "working_dir": str(workspace_dir),
                },
            },
        )
        assert p_resp.status_code == 201
        parent_id = p_resp.json()["id"]
        assert p_resp.json()["display_parent_conversation_id"] is None

        c_resp = client.post(
            "/api/conversations",
            json={
                "agent": {
                    "kind": "Agent",
                    "llm": {"model": "gpt-4o", "usage_id": "t"},
                },
                "workspace": {
                    "kind": "LocalWorkspace",
                    "working_dir": str(workspace_dir),
                },
                "parent_conversation_id": parent_id,
            },
        )
        assert c_resp.status_code == 201
        child_id = c_resp.json()["id"]
        assert c_resp.json()["display_parent_conversation_id"] == parent_id
        sidecar = read_display_parent_sidecar(
            conversations_dir / child_id.replace("-", "")
        )
        assert sidecar.present is True
        assert str(sidecar.display_parent_conversation_id) == parent_id

        top_resp = client.post(
            "/api/conversations",
            json={
                "agent": {
                    "kind": "Agent",
                    "llm": {"model": "gpt-4o", "usage_id": "t"},
                },
                "workspace": {
                    "kind": "LocalWorkspace",
                    "working_dir": str(workspace_dir),
                },
                "parent_conversation_id": parent_id,
                "display_parent_conversation_id": None,
            },
        )
        assert top_resp.status_code == 201
        assert "display_parent_conversation_id" in top_resp.json()
        assert top_resp.json()["display_parent_conversation_id"] is None

        grouped_resp = client.post(
            "/api/conversations",
            json={
                "agent": {
                    "kind": "Agent",
                    "llm": {"model": "gpt-4o", "usage_id": "t"},
                },
                "workspace": {
                    "kind": "LocalWorkspace",
                    "working_dir": str(workspace_dir),
                },
                "display_parent_conversation_id": parent_id,
            },
        )
        assert grouped_resp.status_code == 201
        grouped_id = grouped_resp.json()["id"]
        assert grouped_resp.json()["display_parent_conversation_id"] == parent_id
        assert grouped_resp.json()["parent_conversation_id"] is None

        reuse_resp = client.post(
            "/api/conversations",
            json={
                "conversation_id": grouped_id,
                "agent": {
                    "kind": "Agent",
                    "llm": {"model": "gpt-4o", "usage_id": "t"},
                },
                "workspace": {
                    "kind": "LocalWorkspace",
                    "working_dir": str(workspace_dir),
                },
                "display_parent_conversation_id": str(uuid4()),
            },
        )
        assert reuse_resp.status_code == 200
        assert reuse_resp.json()["display_parent_conversation_id"] == parent_id

        missing_resp = client.post(
            "/api/conversations",
            json={
                "agent": {
                    "kind": "Agent",
                    "llm": {"model": "gpt-4o", "usage_id": "t"},
                },
                "workspace": {
                    "kind": "LocalWorkspace",
                    "working_dir": str(workspace_dir),
                },
                "display_parent_conversation_id": str(uuid4()),
            },
        )
        assert missing_resp.status_code == 404

        self_id = str(uuid4())
        self_resp = client.post(
            "/api/conversations",
            json={
                "conversation_id": self_id,
                "agent": {
                    "kind": "Agent",
                    "llm": {"model": "gpt-4o", "usage_id": "t"},
                },
                "workspace": {
                    "kind": "LocalWorkspace",
                    "working_dir": str(workspace_dir),
                },
                "display_parent_conversation_id": self_id,
            },
        )
        assert self_resp.status_code == 409

        acp_resp = client.post(
            "/api/conversations",
            json={
                "agent": {
                    "kind": "ACPAgent",
                    "acp_command": ["echo"],
                    "acp_server": "codex",
                },
                "workspace": {
                    "kind": "LocalWorkspace",
                    "working_dir": str(workspace_dir),
                },
                "display_parent_conversation_id": parent_id,
            },
        )
        assert acp_resp.status_code == 201
        assert acp_resp.json()["display_parent_conversation_id"] == parent_id


@pytest.mark.asyncio
async def test_create_rejects_broken_metadata_target_with_404(tmp_path):
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    conversations_dir = tmp_path / "conversations"
    broken_id = uuid4()
    broken_dir = conversations_dir / broken_id.hex
    broken_dir.mkdir(parents=True)
    (broken_dir / "meta.json").write_text("{corrupt")

    async with ConversationService(conversations_dir=conversations_dir) as svc:
        with pytest.raises(NotFound):
            await svc.start_conversation(
                _start_request(
                    workspace_dir,
                    display_parent_conversation_id=broken_id,
                )
            )


@pytest.mark.asyncio
async def test_start_child_conversation_materializes_parent(tmp_path):
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    conversations_dir = tmp_path / "conversations"

    async with ConversationService(conversations_dir=conversations_dir) as svc:
        grandparent, _ = await svc.start_conversation(_start_request(workspace_dir))
        parent, _ = await svc.start_conversation(
            _start_request(workspace_dir, display_parent_conversation_id=grandparent.id)
        )
        child_resp = await svc.start_child_conversation(
            parent.id, StartChildConversationRequest(task="Do work")
        )
        assert child_resp is not None
        child_info = await svc.get_conversation(child_resp.conversation_id)
        assert child_info is not None
        assert child_info.parent_conversation_id == parent.id
        assert child_info.display_parent_conversation_id == parent.id
        sidecar = read_display_parent_sidecar(
            conversations_dir / child_resp.conversation_id.hex
        )
        assert sidecar.present is True
        assert sidecar.display_parent_conversation_id == parent.id


@pytest.mark.asyncio
async def test_fork_conversation_preserves_source_sidecar_and_legacy_absence(tmp_path):
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    conversations_dir = tmp_path / "conversations"

    async with ConversationService(conversations_dir=conversations_dir) as svc:
        group_target, _ = await svc.start_conversation(_start_request(workspace_dir))
        src_grouped, _ = await svc.start_conversation(
            _start_request(
                workspace_dir, display_parent_conversation_id=group_target.id
            )
        )
        src_null, _ = await svc.start_conversation(
            _start_request(workspace_dir, display_parent_conversation_id=None)
        )
        src_legacy, _ = await svc.start_conversation(_start_request(workspace_dir))
        src_legacy_id = src_legacy.id

        fork_grouped = await svc.fork_conversation(src_grouped.id)
        assert fork_grouped is not None
        assert fork_grouped.display_parent_conversation_id == group_target.id
        assert (
            read_display_parent_sidecar(
                conversations_dir / fork_grouped.id.hex
            ).display_parent_conversation_id
            == group_target.id
        )

        await svc.delete_conversation(group_target.id)
        fork_dangling = await svc.fork_conversation(src_grouped.id)
        assert fork_dangling is not None
        assert fork_dangling.display_parent_conversation_id == group_target.id

        fork_null = await svc.fork_conversation(src_null.id)
        assert fork_null is not None
        assert "display_parent_conversation_id" in fork_null.model_dump(mode="json")
        assert (
            fork_null.model_dump(mode="json")["display_parent_conversation_id"] is None
        )

    display_parent_path(conversations_dir / src_legacy_id.hex).unlink()
    async with ConversationService(conversations_dir=conversations_dir) as restarted:
        fork_legacy = await restarted.fork_conversation(src_legacy_id)
        assert fork_legacy is not None
        assert "display_parent_conversation_id" not in fork_legacy.model_dump(
            mode="json"
        )
        assert not display_parent_path(conversations_dir / fork_legacy.id.hex).exists()


@pytest.mark.projects_on
@pytest.mark.asyncio
async def test_project_worker_excludes_coordinator_display_parent(tmp_path):
    from openhands.sdk.profiles import OpenHandsAgentProfile

    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    conversations_dir = tmp_path / "conversations"
    stores = ServerStores.from_config(Config())
    profile = OpenHandsAgentProfile(name="worker", llm_profile_ref="default")
    stores.agent_profiles.save(profile)
    project = ProjectItem(name="Proj", worker_agent_profile_id=profile.id)
    stores.projects.save(PersistedProjects(projects=[project]))

    async with ConversationService(
        conversations_dir=conversations_dir, stores=stores
    ) as svc:
        top_group, _ = await svc.start_conversation(_start_request(workspace_dir))
        coordinator, _ = await svc.start_conversation(
            _start_request(
                workspace_dir,
                tags={"project": project.id.hex},
                display_parent_conversation_id=top_group.id,
            )
        )
        stores.projects.save(
            PersistedProjects(
                projects=[
                    project.model_copy(
                        update={"coordinator_conversation_id": coordinator.id}
                    )
                ]
            )
        )
        coord_service = await svc.get_event_service(coordinator.id)
        assert coord_service is not None

        with patch.object(
            svc, "start_conversation", wraps=svc.start_conversation
        ) as start_spy:
            with patch(
                "openhands.agent_server.conversation_service.launch_source",
                return_value=_make_agent(),
            ):
                worker_resp = await svc.projects.start_worker(
                    coord_service,
                    StartChildConversationRequest(task="Worker task"),
                )

        assert worker_resp.parent_conversation_id == coordinator.id
        passed_req = start_spy.call_args.args[0]
        assert "display_parent_conversation_id" not in passed_req.model_fields_set
        worker_info = await svc.get_conversation(worker_resp.conversation_id)
        assert worker_info is not None
        assert worker_info.parent_conversation_id == coordinator.id
        assert worker_info.display_parent_conversation_id == coordinator.id


@pytest.mark.projects_on
@pytest.mark.asyncio
async def test_patch_semantics_cycles_project_guard_and_meta_isolation(tmp_path):
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    conversations_dir = tmp_path / "conversations"
    stores = ServerStores.from_config(Config())
    project = ProjectItem(name="Proj")
    stores.projects.save(PersistedProjects(projects=[project]))

    app = _make_local_app(conversations_dir)
    with TestClient(app) as client:
        a = client.post(
            "/api/conversations",
            json={
                "agent": {
                    "kind": "Agent",
                    "llm": {"model": "gpt-4o", "usage_id": "t"},
                },
                "workspace": {
                    "kind": "LocalWorkspace",
                    "working_dir": str(workspace_dir),
                },
            },
        ).json()["id"]
        b = client.post(
            "/api/conversations",
            json={
                "agent": {
                    "kind": "Agent",
                    "llm": {"model": "gpt-4o", "usage_id": "t"},
                },
                "workspace": {
                    "kind": "LocalWorkspace",
                    "working_dir": str(workspace_dir),
                },
                "display_parent_conversation_id": a,
            },
        ).json()["id"]
        c = client.post(
            "/api/conversations",
            json={
                "agent": {
                    "kind": "Agent",
                    "llm": {"model": "gpt-4o", "usage_id": "t"},
                },
                "workspace": {
                    "kind": "LocalWorkspace",
                    "working_dir": str(workspace_dir),
                },
                "display_parent_conversation_id": b,
            },
        ).json()["id"]

        # 409 self / 2-node / 3-node cycles
        assert (
            client.patch(
                f"/api/conversations/{a}",
                json={"display_parent_conversation_id": a},
            ).status_code
            == 409
        )
        assert (
            client.patch(
                f"/api/conversations/{a}",
                json={"display_parent_conversation_id": b},
            ).status_code
            == 409
        )
        assert (
            client.patch(
                f"/api/conversations/{a}",
                json={"display_parent_conversation_id": c},
            ).status_code
            == 409
        )
        # 404 missing target
        assert (
            client.patch(
                f"/api/conversations/{a}",
                json={"display_parent_conversation_id": str(uuid4())},
            ).status_code
            == 404
        )

        # Omitted display_parent_conversation_id preserves c -> b
        meta_path = conversations_dir / c.replace("-", "") / "meta.json"
        meta_before = meta_path.read_text()
        assert (
            client.patch(
                f"/api/conversations/{c}", json={"title": "Renamed"}
            ).status_code
            == 200
        )
        assert (
            client.get(f"/api/conversations/{c}").json()[
                "display_parent_conversation_id"
            ]
            == b
        )
        assert json.loads(meta_path.read_text())["title"] == "Renamed"

        # display_parent-only PATCH does NOT touch meta.json
        meta_after_rename = meta_path.read_text()
        meta_mtime_before = meta_path.stat().st_mtime_ns
        assert (
            client.patch(
                f"/api/conversations/{c}",
                json={"display_parent_conversation_id": a},
            ).status_code
            == 200
        )
        assert meta_path.read_text() == meta_after_rename
        assert meta_path.stat().st_mtime_ns == meta_mtime_before
        assert meta_before != meta_after_rename
        assert (
            client.get(f"/api/conversations/{c}").json()[
                "display_parent_conversation_id"
            ]
            == a
        )

        # Clear to explicit null
        assert (
            client.patch(
                f"/api/conversations/{c}",
                json={"display_parent_conversation_id": None},
            ).status_code
            == 200
        )
        c_payload = client.get(f"/api/conversations/{c}").json()
        assert "display_parent_conversation_id" in c_payload
        assert c_payload["display_parent_conversation_id"] is None

        # Combined PATCH {title, display_parent_conversation_id}
        assert (
            client.patch(
                f"/api/conversations/{c}",
                json={"title": "Combined", "display_parent_conversation_id": a},
            ).status_code
            == 200
        )
        c_combined = client.get(f"/api/conversations/{c}").json()
        assert c_combined["title"] == "Combined"
        assert c_combined["display_parent_conversation_id"] == a

        # 422 when tags would make it a project member
        assert (
            client.patch(
                f"/api/conversations/{c}",
                json={
                    "tags": {"project": project.id.hex},
                    "display_parent_conversation_id": b,
                },
            ).status_code
            == 422
        )

    async with ConversationService(
        conversations_dir=conversations_dir, stores=stores
    ) as svc:
        target, _ = await svc.start_conversation(_start_request(workspace_dir))
        member, _ = await svc.start_conversation(
            _start_request(workspace_dir, tags={"project": project.id.hex})
        )
        with pytest.raises(Unprocessable):
            await svc.projects.update_conversation_from_client(
                member.id,
                UpdateConversationRequest(display_parent_conversation_id=target.id),
            )
        with pytest.raises(Unprocessable):
            await svc.projects.update_conversation_from_client(
                member.id,
                UpdateConversationRequest(
                    tags={"note": "x"},
                    display_parent_conversation_id=target.id,
                ),
            )


@pytest.mark.asyncio
async def test_od1_updated_at_bump_sort_order_and_cache_invalidation(tmp_path):
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    conversations_dir = tmp_path / "conversations"

    async with ConversationService(conversations_dir=conversations_dir) as svc:
        p, _ = await svc.start_conversation(_start_request(workspace_dir))
        await asyncio.sleep(0.01)
        c1, _ = await svc.start_conversation(_start_request(workspace_dir))
        await asyncio.sleep(0.01)
        c2, _ = await svc.start_conversation(_start_request(workspace_dir))

        initial_page = await svc.search_conversations(
            sort_order=ConversationSortOrder.UPDATED_AT_DESC
        )
        assert [item.id for item in initial_page.items] == [c2.id, c1.id, p.id]
        c1_initial_updated = next(
            i for i in initial_page.items if i.id == c1.id
        ).updated_at

        # Same-value no-op PATCH keeps updated_at unchanged
        await asyncio.sleep(0.01)
        assert await svc.update_conversation(
            c1.id, UpdateConversationRequest(display_parent_conversation_id=None)
        )
        noop_c1 = await svc.get_conversation(c1.id)
        assert noop_c1 is not None
        assert noop_c1.updated_at == c1_initial_updated

        # Changing value bumps updated_at and moves c1 to top
        await asyncio.sleep(0.01)
        assert await svc.update_conversation(
            c1.id, UpdateConversationRequest(display_parent_conversation_id=p.id)
        )
        bumped_c1 = await svc.get_conversation(c1.id)
        assert bumped_c1 is not None
        assert bumped_c1.display_parent_conversation_id == p.id
        assert bumped_c1.updated_at > c1_initial_updated

        sorted_page = await svc.search_conversations(
            sort_order=ConversationSortOrder.UPDATED_AT_DESC
        )
        assert [item.id for item in sorted_page.items] == [c1.id, c2.id, p.id]

    async with ConversationService(conversations_dir=conversations_dir) as restarted:
        reloaded_page = await restarted.search_conversations(
            sort_order=ConversationSortOrder.UPDATED_AT_DESC
        )
        assert [item.id for item in reloaded_page.items] == [c1.id, c2.id, p.id]
        reloaded_c1 = reloaded_page.items[0]
        assert reloaded_c1.display_parent_conversation_id == p.id
        assert reloaded_c1.updated_at > c1_initial_updated

        assert await restarted.set_docker_display_parent(
            c2.id, p.id, bump_updated_at=True
        )
        refreshed_c2 = await restarted.get_conversation(c2.id)
        assert refreshed_c2 is not None
        assert refreshed_c2.display_parent_conversation_id == p.id


@pytest.mark.asyncio
async def test_fast_non_hydrating_patch_on_idle_acp_and_save_meta_untouched(tmp_path):
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    conversations_dir = tmp_path / "conversations"
    acp_id = uuid4()

    async with ConversationService(conversations_dir=conversations_dir) as svc:
        parent, _ = await svc.start_conversation(_start_request(workspace_dir))
        await svc.activate_credential_binding(
            acp_id,
            "CODEX_AUTH_JSON",
            HttpVersionedCredentialBinding(
                "https://app.test/api/credential",
                {"Authorization": "Bearer initial"},
            ),
        )
        await svc.start_conversation(
            StartConversationRequest(
                conversation_id=acp_id,
                agent=ACPAgent(acp_command=["codex-acp"], acp_server="codex"),
                workspace=LocalWorkspace(working_dir=str(workspace_dir)),
            )
        )
        parent_id = parent.id

    async with ConversationService(conversations_dir=conversations_dir) as restarted:
        with patch.object(
            restarted,
            "_get_or_load_event_service",
            side_effect=AssertionError("should not hydrate idle conversation"),
        ):
            updated = await restarted.update_conversation(
                acp_id,
                UpdateConversationRequest(display_parent_conversation_id=parent_id),
            )
        assert updated is True
        assert restarted._event_services == {}
        info = await restarted.get_conversation(acp_id)
        assert info is not None
        assert info.display_parent_conversation_id == parent_id


@pytest.mark.asyncio
async def test_event_service_save_meta_does_not_touch_sidecar(tmp_path):
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    conversations_dir = tmp_path / "conversations"

    async with ConversationService(conversations_dir=conversations_dir) as svc:
        parent, _ = await svc.start_conversation(_start_request(workspace_dir))
        child, _ = await svc.start_conversation(
            _start_request(workspace_dir, display_parent_conversation_id=parent.id)
        )
        es = await svc.get_event_service(child.id)
        assert es is not None

        await es.save_meta(es.stored.model_copy(update={"title": "Auto Title"}))

        sidecar = read_display_parent_sidecar(conversations_dir / child.id.hex)
        assert sidecar.present is True
        assert sidecar.display_parent_conversation_id == parent.id
        meta = json.loads((conversations_dir / child.id.hex / "meta.json").read_text())
        assert meta.get("display_parent_conversation_id") is None


@pytest.mark.asyncio
async def test_webhook_emits_updated_display_parent_on_patch(tmp_path):
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    conversations_dir = tmp_path / "conversations"
    posted: list[dict] = []

    from typing import cast

    from openhands.agent_server.conversation_service import (
        ConversationWebhookSubscriber,
    )

    class _FakeSub:
        def __init__(self, spec):
            self.spec = spec

        async def post_conversation_info(self, info):
            posted.append(info.model_dump(mode="json"))

    async with ConversationService(
        conversations_dir=conversations_dir,
        webhook_specs=[WebhookSpec(base_url="http://webhook.test")],
    ) as svc:
        svc._conversation_webhook_subscribers = [
            cast(
                ConversationWebhookSubscriber,
                _FakeSub(WebhookSpec(base_url="http://webhook.test")),
            )
        ]
        parent, _ = await svc.start_conversation(_start_request(workspace_dir))
        child, _ = await svc.start_conversation(_start_request(workspace_dir))
        await asyncio.sleep(0.05)
        posted.clear()

        await svc.update_conversation(
            child.id,
            UpdateConversationRequest(display_parent_conversation_id=parent.id),
        )
        await asyncio.sleep(0.05)

    assert len(posted) == 1
    assert posted[0]["display_parent_conversation_id"] == str(parent.id)

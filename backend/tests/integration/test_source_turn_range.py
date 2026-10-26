"""
Integration tests for checkpoint source turn ranges.

A checkpoint records only the turns that produced it: turns since the session's
previous checkpoint, within the same isolation boundary send_message uses
(fork-local turns for forks, post-mount turns for mounts).
"""
import uuid

from app.db.models import CommitModel

# ── Helpers ───────────────────────────────────────────────────────────────────

def _create_repo(client, name="Turn Range Test Repo"):
    r = client.post("/api/v2/repos", json={"name": name})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _create_session(client, repo_id, title="test session"):
    r = client.post(f"/api/v4/chat/spaces/{repo_id}/sessions", json={
        "title": title, "provider": "openrouter", "model": "mock",
    })
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _send(client, session_id, message="hello", **kwargs):
    r = client.post("/api/v4/chat/send", json={
        "session_id": session_id,
        "provider": "openrouter",
        "model": "mock",
        "message": message,
        "use_mock": True,
        **kwargs,
    })
    assert r.status_code == 200, r.text
    return r.json()


def _commit(client, repo_id, session_id, message="checkpoint", **kwargs):
    r = client.post("/api/v4/chat/commit", json={
        "repo_id": repo_id,
        "session_id": session_id,
        "message": message,
        **kwargs,
    })
    assert r.status_code == 201, r.text
    return r.json()


def _fork(client, repo_id, checkpoint_id):
    r = client.post("/api/v5/lineage/sessions/fork", json={
        "space_id": repo_id, "checkpoint_id": checkpoint_id,
    })
    assert r.status_code == 201, r.text
    return r.json()["session_id"]


def _source_turns(client, checkpoint_id):
    r = client.get(f"/api/v5/lineage/checkpoints/{checkpoint_id}/source-turns")
    assert r.status_code == 200, r.text
    return r.json()


def _range(commit):
    tr = commit["source_turn_range"]
    return (tr["first_sequence_number"], tr["last_sequence_number"], tr["turn_count"])


# ── Range scoping ─────────────────────────────────────────────────────────────

def test_first_checkpoint_covers_all_turns(client):
    repo_id = _create_repo(client)
    session_id = _create_session(client, repo_id)
    _send(client, session_id, "first message")
    _send(client, session_id, "second message")

    commit = _commit(client, repo_id, session_id)

    assert commit["source_turn_range"]["session_id"] == session_id
    assert _range(commit) == (0, 3, 4)


def test_second_checkpoint_covers_only_new_turns(client):
    repo_id = _create_repo(client)
    session_id = _create_session(client, repo_id)
    _send(client, session_id, "a")
    _send(client, session_id, "b")
    first = _commit(client, repo_id, session_id, "first")

    _send(client, session_id, "c")
    _send(client, session_id, "d")
    second = _commit(client, repo_id, session_id, "second")

    assert _range(first) == (0, 3, 4)
    assert _range(second) == (4, 7, 4)
    turns = _source_turns(client, second["id"])
    assert [t["content"] for t in turns if t["role"] == "user"] == ["c", "d"]


def test_checkpoint_with_no_new_turns_has_no_range(client):
    repo_id = _create_repo(client)
    session_id = _create_session(client, repo_id)
    _send(client, session_id, "a")
    _commit(client, repo_id, session_id, "first")

    second = _commit(client, repo_id, session_id, "second, nothing new")

    assert second["source_turn_range"] is None


def test_fork_checkpoint_covers_only_fork_local_turns(client):
    repo_id = _create_repo(client)
    main_session = _create_session(client, repo_id)
    _send(client, main_session, "main work")
    base = _commit(client, repo_id, main_session, "base")

    fork_session = _fork(client, repo_id, base["id"])
    _send(client, fork_session, "fork a")
    _send(client, fork_session, "fork b")
    fork_ckpt = _commit(client, repo_id, fork_session, "fork checkpoint")

    # Forking creates no turns, so the first fork turn (sequence 0) counts.
    assert fork_ckpt["source_turn_range"]["session_id"] == fork_session
    assert _range(fork_ckpt) == (0, 3, 4)

    _send(client, fork_session, "fork c")
    fork_ckpt2 = _commit(client, repo_id, fork_session, "fork checkpoint 2")
    assert _range(fork_ckpt2) == (4, 5, 2)


def test_mounted_checkpoint_covers_only_post_mount_turns(client):
    repo_id = _create_repo(client)
    other_session = _create_session(client, repo_id, "other")
    _send(client, other_session, "other work")
    mounted = _commit(client, repo_id, other_session, "to mount")

    session_id = _create_session(client, repo_id)
    _send(client, session_id, "before mount 1")
    _send(client, session_id, "before mount 2")  # seq 0..3
    mount = {"mounted_checkpoint_id": mounted["id"], "history_base_seq": 3}
    _send(client, session_id, "after mount", **mount)  # seq 4..5

    commit = _commit(client, repo_id, session_id, "mounted checkpoint", **mount)

    assert _range(commit) == (4, 5, 2)
    turns = _source_turns(client, commit["id"])
    assert [t["content"] for t in turns if t["role"] == "user"] == ["after mount"]


# ── Read paths ────────────────────────────────────────────────────────────────

def test_source_turns_endpoint_returns_turns(client):
    repo_id = _create_repo(client)
    session_id = _create_session(client, repo_id)
    _send(client, session_id, "design the API")
    _send(client, session_id, "add error handling")
    commit = _commit(client, repo_id, session_id)

    turns = _source_turns(client, commit["id"])

    assert [t["role"] for t in turns] == ["user", "assistant", "user", "assistant"]
    assert turns[0]["content"] == "design the API"
    assert turns[2]["content"] == "add error handling"
    assert all(t["role"] != "system" for t in turns)
    seqs = [t["sequence_number"] for t in turns]
    assert seqs == sorted(seqs)


def test_source_turns_empty_without_range(client):
    repo_id = _create_repo(client)
    session_id = _create_session(client, repo_id)
    commit = _commit(client, repo_id, session_id, "no turns")

    assert commit["source_turn_range"] is None
    assert _source_turns(client, commit["id"]) == []


def test_source_turns_not_found_checkpoint(client):
    r = client.get(f"/api/v5/lineage/checkpoints/{uuid.uuid4()}/source-turns")
    assert r.status_code == 404


def test_malformed_range_metadata_is_ignored(client, db_session):
    repo_id = _create_repo(client)
    session_id = _create_session(client, repo_id)
    _send(client, session_id, "hello")
    commit = _commit(client, repo_id, session_id)

    row = db_session.get(CommitModel, uuid.UUID(commit["id"]))
    row.metadata_ = {"session_id": session_id, "source_turn_range": {"session_id": session_id}}
    db_session.commit()

    assert _source_turns(client, commit["id"]) == []
    r = client.get(f"/api/v5/lineage/spaces/{repo_id}")
    assert r.status_code == 200
    assert r.json()["checkpoints"][0]["source_turn_range"] is None


def test_lineage_and_state_include_source_turn_range(client):
    repo_id = _create_repo(client)
    session_id = _create_session(client, repo_id)
    _send(client, session_id, "hello")
    _commit(client, repo_id, session_id)

    lineage = client.get(f"/api/v5/lineage/spaces/{repo_id}").json()
    assert lineage["checkpoints"][0]["source_turn_range"]["turn_count"] == 2

    state = client.get(f"/api/v4/chat/spaces/{repo_id}/state").json()
    assert state["commit"]["source_turn_range"]["turn_count"] == 2

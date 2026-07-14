from __future__ import annotations

from io import BytesIO
import hashlib
import json

import pytest

from scoring.normalized_production_snapshot import (
    SOURCE_STREAM_FORMAT,
    SOURCE_STREAM_TRANSPORT,
)
from scoring.shard_production_snapshot import (
    SHARD_ALGORITHM,
    ShardExportError,
    shard_filename,
    shard_index_for_id,
    shard_jsonl_stream,
)

DIGEST = "a" * 64
SOURCE_MANIFEST_URI = "azure-source-snapshot.manifest.json"


def _psql_payload(records, *, crlf=False):
    separator = b"\r\n" if crlf else b"\n"
    return (
        separator.join(
            json.dumps(
                record,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
            for record in records
        )
        + separator
    )


def _split(
    tmp_path,
    payload,
    *,
    suffix="one",
    shard_count=4,
    expected_count=None,
):
    output_dir = tmp_path / suffix
    manifest_path = tmp_path / f"{suffix}.manifest.json"
    if expected_count is None:
        expected_count = sum(bool(line.strip()) for line in payload.splitlines())
    manifest = shard_jsonl_stream(
        BytesIO(payload),
        output_dir=output_dir,
        manifest_path=manifest_path,
        repository_id="zenodo",
        shard_count=shard_count,
        expected_count=expected_count,
        source_snapshot_ref="azure-restored-records-2026-07-14",
        source_manifest_uri=SOURCE_MANIFEST_URI,
        source_manifest_sha256=DIGEST,
        buffer_bytes=1024,
    )
    return output_dir, manifest_path, manifest


def test_stable_sha256_modulo_vectors_are_frozen():
    assert {
        record_id: shard_index_for_id(record_id, 4)
        for record_id in (
            "alpha",
            "beta",
            "gamma",
            "record-001",
            "record-002",
            "record-003",
        )
    } == {
        "alpha": 0,
        "beta": 3,
        "gamma": 3,
        "record-001": 1,
        "record-002": 3,
        "record-003": 0,
    }


def test_psql_stream_splits_into_sorted_reconciled_deterministic_shards(tmp_path):
    records = [
        {"id": f"record-{index:03d}", "repository": "zenodo", "doi": None}
        for index in range(1, 25)
    ]
    payload = _psql_payload(records, crlf=True)
    first_dir, first_manifest_path, first = _split(tmp_path, payload)
    second_dir, _, second = _split(tmp_path, payload, suffix="two")

    assert first_manifest_path.is_file()
    assert first["complete"] is True
    assert first["manifest_contract"] == {
        "name": "normalized-production-shards",
        "version": "1.0.1",
    }
    assert first["source_snapshot_manifest"] == {
        "uri": SOURCE_MANIFEST_URI,
        "sha256": DIGEST,
    }
    assert first["partition"]["algorithm"] == SHARD_ALGORITHM
    assert first["input"] == {
        "format": SOURCE_STREAM_FORMAT,
        "transport": SOURCE_STREAM_TRANSPORT,
        "row_count": len(records),
        "byte_count": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    assert first["reconciliation"] == {
        "expected_rows": len(records),
        "input_rows": len(records),
        "shard_rows": len(records),
        "valid": True,
    }
    assert sum(shard["row_count"] for shard in first["shards"]) == len(records)

    observed_ids = []
    for index, shard in enumerate(first["shards"]):
        first_path = first_dir / shard_filename(index, 4)
        second_path = second_dir / shard_filename(index, 4)
        shard_bytes = first_path.read_bytes()
        assert b"\r\n" not in shard_bytes
        assert shard_bytes == second_path.read_bytes()
        assert shard["row_count"] == second["shards"][index]["row_count"]
        assert shard["byte_count"] == len(shard_bytes)
        assert shard["sha256"] == hashlib.sha256(shard_bytes).hexdigest()
        shard_records = [json.loads(line) for line in shard_bytes.splitlines()]
        shard_ids = [record["id"] for record in shard_records]
        assert shard_ids == sorted(shard_ids)
        assert all(shard_index_for_id(record_id, 4) == index for record_id in shard_ids)
        observed_ids.extend(shard_ids)
    assert sorted(observed_ids, key=lambda value: value.encode("utf-8")) == [
        record["id"] for record in records
    ]


@pytest.mark.parametrize(
    ("records", "message"),
    [
        (
            [
                {"id": "z-last", "repository": "zenodo"},
                {"id": "a-first", "repository": "zenodo"},
            ],
            "strictly sorted",
        ),
        (
            [{"id": "record-001", "repository": "dryad"}],
            "repository does not match",
        ),
    ],
)
def test_invalid_psql_stream_never_publishes_a_manifest(tmp_path, records, message):
    output_dir = tmp_path / "shards"
    manifest_path = tmp_path / "source.manifest.json"
    with pytest.raises(ShardExportError, match=message):
        shard_jsonl_stream(
            BytesIO(_psql_payload(records)),
            output_dir=output_dir,
            manifest_path=manifest_path,
            repository_id="zenodo",
            shard_count=4,
            expected_count=len(records),
            source_snapshot_ref="snapshot",
            source_manifest_uri=SOURCE_MANIFEST_URI,
            source_manifest_sha256=DIGEST,
            buffer_bytes=1024,
        )
    assert not manifest_path.exists()
    assert not any(output_dir.glob("*.jsonl"))


def test_non_finite_json_number_is_rejected(tmp_path):
    payload = b'{"id":"record-001","repository":"zenodo","views":NaN}\n'
    with pytest.raises(ShardExportError, match="non-finite"):
        _split(tmp_path, payload)


def test_duplicate_json_keys_are_rejected(tmp_path):
    payload = b'{"id":"record-001","id":"record-002","repository":"zenodo"}\n'
    with pytest.raises(ShardExportError, match="duplicate JSON object key"):
        _split(tmp_path, payload)


def test_psql_raw_bytes_preserve_escaped_values_and_utf8_without_headers(tmp_path):
    description = "line one\ncolumn\tpath\\snowman ☃"
    title = "Café Ω 中 😀"
    record = {
        "id": "escape-001",
        "repository": "zenodo",
        "description": description,
        "title": title,
    }
    payload = _psql_payload([record])
    expected = (
        '{"id":"escape-001","repository":"zenodo",'
        '"description":"line one\\ncolumn\\tpath\\\\snowman ☃",'
        '"title":"Café Ω 中 😀"}\n'
    ).encode("utf-8")
    assert payload == expected
    assert b"row_to_json" not in payload
    assert b"(1 row)" not in payload

    output_dir, _, manifest = _split(tmp_path, payload, shard_count=1, expected_count=1)
    shard_bytes = (output_dir / shard_filename(0, 1)).read_bytes()
    assert shard_bytes == expected
    restored = json.loads(shard_bytes)
    assert restored["description"] == description
    assert restored["title"] == title
    assert manifest["input"]["format"] == SOURCE_STREAM_FORMAT


@pytest.mark.parametrize(
    "payload",
    [
        b'row_to_json\n{"id":"record-001","repository":"zenodo"}\n',
        b'{"id":"record-001","repository":"zenodo"}\n(1 row)\n',
    ],
)
def test_psql_headers_and_footers_are_rejected(tmp_path, payload):
    with pytest.raises(ShardExportError, match="malformed"):
        _split(tmp_path, payload)


def test_utf8_byte_order_matches_postgresql_c_collation(tmp_path):
    ids = ["A", "z", "é", "Ω", "中", "😀"]
    assert ids == sorted(ids, key=lambda value: value.encode("utf-8"))
    records = [{"id": record_id, "repository": "zenodo"} for record_id in ids]
    output_dir, _, _ = _split(
        tmp_path,
        _psql_payload(records),
        shard_count=1,
        expected_count=len(records),
    )
    observed = [
        json.loads(line)["id"]
        for line in (output_dir / shard_filename(0, 1)).read_bytes().splitlines()
    ]
    assert observed == ids

    locale_ordered = [records[0], records[2], records[1]]
    with pytest.raises(ShardExportError, match="UTF-8 records.id bytes"):
        _split(
            tmp_path,
            _psql_payload(locale_ordered),
            suffix="locale-order",
            shard_count=1,
            expected_count=len(locale_ordered),
        )


def test_truncated_psql_stream_cannot_publish_shards_or_manifest(tmp_path):
    payload = _psql_payload([{"id": "record-001", "repository": "zenodo"}])
    output_dir = tmp_path / "truncated"
    manifest_path = tmp_path / "truncated.manifest.json"
    with pytest.raises(ShardExportError, match="expected 2, got 1"):
        shard_jsonl_stream(
            BytesIO(payload),
            output_dir=output_dir,
            manifest_path=manifest_path,
            repository_id="zenodo",
            shard_count=2,
            expected_count=2,
            source_snapshot_ref="snapshot",
            source_manifest_uri=SOURCE_MANIFEST_URI,
            source_manifest_sha256=DIGEST,
            buffer_bytes=1024,
        )
    assert not manifest_path.exists()
    assert not any(output_dir.glob("*.jsonl"))
    assert not any(output_dir.glob("*.partial"))

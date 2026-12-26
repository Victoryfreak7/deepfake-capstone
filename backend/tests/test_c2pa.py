from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from backend.app.services.c2pa import inspect_c2pa_metadata


def _write_plain_mp4(dst: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x64:d=0.4",
            "-c:v",
            "libx264",
            str(dst),
        ],
        check=True,
        timeout=20,
    )


def test_c2pa_absent_on_plain_mp4(tmp_path: Path) -> None:
    mp4 = tmp_path / "plain.mp4"
    _write_plain_mp4(mp4)
    info = inspect_c2pa_metadata(mp4)
    assert info["available"] is True
    assert info["status"] == "absent"
    assert info["active_manifest"] is None
    assert "not proof" in info["note"].lower()


def test_c2pa_present_manifest_parsed(tmp_path: Path, monkeypatch) -> None:
    fake_store = {
        "active_manifest": "urn:uuid:1234",
        "manifests": {
            "urn:uuid:1234": {
                "title": "Sample Clip",
                "claim_generator": "TestCamera/1.0",
                "signature_info": {"issuer": "Test Authority"},
                "assertions": [{"label": "c2pa.actions"}, {"label": "c2pa.hash.data"}],
            }
        },
        "validation_results": {
            "activeManifest": {
                "success": [{"code": "claimSignature.validated"}],
                "informational": [],
                "failure": [],
            }
        },
    }

    class _FakeReader:
        @classmethod
        def try_create(cls, _path: str):
            return cls()

        def json(self) -> str:
            return json.dumps(fake_store)

        def get_validation_state(self) -> str:
            return "Valid"

        def close(self) -> None:
            return None

    monkeypatch.setitem(sys.modules, "c2pa", SimpleNamespace(Reader=_FakeReader))
    info = inspect_c2pa_metadata(tmp_path / "signed.mp4")
    assert info["available"] is True
    assert info["status"] == "present"
    assert info["active_manifest"] == "urn:uuid:1234"
    assert info["claim_generator"] == "TestCamera/1.0"
    assert info["issuer"] == "Test Authority"
    assert info["title"] == "Sample Clip"
    assert info["validation_state"] == "Valid"
    assert info["validation_codes"] == ["claimSignature.validated"]
    assert info["assertions"] == ["c2pa.actions", "c2pa.hash.data"]
    assert "not proof" in info["note"].lower()


def test_c2pa_missing_package_and_error_fail_soft(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "c2pa", None)
    info = inspect_c2pa_metadata(tmp_path / "any.mp4")
    assert info["available"] is False
    assert info["status"] == "unavailable"

    class _BoomReader:
        @classmethod
        def try_create(cls, _path: str):
            raise RuntimeError("corrupt bmff box")

    monkeypatch.setitem(sys.modules, "c2pa", SimpleNamespace(Reader=_BoomReader))
    err_info = inspect_c2pa_metadata(tmp_path / "bad.mp4")
    assert err_info["available"] is True
    assert err_info["status"] == "error"
    assert "not proof" in err_info["note"].lower()

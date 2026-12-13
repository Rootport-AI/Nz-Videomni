"""The pi-H3 installer (install-MiniMaxH3-pi-H3.bat -> scripts/install_model.ps1's
version menu -> the opt-in descriptors 41 / 42), read as text — nothing is run,
nothing is fetched.

What is pinned here:

1. the bat is pure ASCII with CRLF line endings (cmd.exe reads it with the OEM
   code page), has install-UETrack.bat's shape, echoes no text, and passes the
   MENU NAME ``MiniMaxH3-pi-H3`` (not a descriptor id) as ``-BaseModel``;
2. install_model.ps1 keeps its UTF-8 BOM (Windows PowerShell 5.1 reads a
   BOM-less file as ANSI), knows the menu name and both real ids, and shows
   the menu before it takes the lock and starts the transcript;
3. the menu's ids are exactly the ids of 41 / 42, no manifest is named after
   the menu, ``IsPiH3`` matches both ids, and neither id is ``MiniMaxH3``
   (so install_ltx.ps1's H3 venv / Spark-H3 block never runs for them);
4. install_ltx.ps1 checks a base-model descriptor's ``assets`` against every
   manifest's downloads, and ``default_file`` / ``known_weights`` against the
   descriptor's own.
"""

from __future__ import annotations

import fnmatch
import json
import re

from config import PROJECT_ROOT

BAT = PROJECT_ROOT / "install-MiniMaxH3-pi-H3.bat"
UETRACK_BAT = PROJECT_ROOT / "install-UETrack.bat"
INSTALL_MODEL = PROJECT_ROOT / "scripts" / "install_model.ps1"
INSTALL_LTX = PROJECT_ROOT / "scripts" / "install_ltx.ps1"
MANIFESTS = PROJECT_ROOT / "scripts" / "manifests"

MENU_NAME = "MiniMaxH3-pi-H3"
PI_IDS = {"MiniMaxH3-pi-H3-v1.0", "MiniMaxH3-pi-H3-v1.5"}
PI_MANIFESTS = ("41-minimaxh3-pih3-v10.json", "42-minimaxh3-pih3-v15.json")


def _manifest_ids() -> dict[str, str]:
    return {
        path.name: json.loads(path.read_text(encoding="utf-8-sig"))["id"]
        for path in sorted(MANIFESTS.glob("*.json"))
    }


def _code(bat_text: str) -> list[str]:
    """The bat's non-comment, non-blank lines."""
    return [
        line
        for line in bat_text.splitlines()
        if line.strip() and not line.lstrip().lower().startswith("rem")
    ]


def _function(text: str, name: str) -> str:
    """The body of a top-level ``function <name>`` (up to its closing ``}`` at column 0)."""
    match = re.search(rf"^function {re.escape(name)}\b.*?^\}}", text, re.S | re.M)
    assert match, f"the script no longer defines {name}"
    return match.group(0)


# --------------------------------------------------------------------------- #
# the bat
# --------------------------------------------------------------------------- #


def test_bat_is_ascii_with_crlf_line_endings():
    data = BAT.read_bytes()
    assert data, "install-MiniMaxH3-pi-H3.bat is empty"
    assert all(byte < 0x80 for byte in data)
    assert not data.startswith(b"\xef\xbb\xbf")
    assert data.count(b"\n") == data.count(b"\r\n")  # no bare LF
    assert data.count(b"\r") == data.count(b"\r\n")  # no bare CR
    assert data.endswith(b"\r\n")


def test_bat_passes_the_menu_name_and_has_the_uetrack_shape():
    text = BAT.read_bytes().decode("ascii")
    assert re.findall(r"-BaseModel (\S+)", text) == [MENU_NAME]
    code = _code(text)
    assert code == [
        "@echo off",
        "setlocal",
        "title Nz-Videomni Install MiniMax H3 pi-H3",
        'powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\\install_model.ps1" -BaseModel MiniMaxH3-pi-H3',
        'set "RC=%ERRORLEVEL%"',
        "echo.",
        "pause",
        "exit /b %RC%",
    ]
    # Same lines as install-UETrack.bat apart from the title and the -BaseModel.
    uetrack = [
        line.replace("Install UETrack", "Install MiniMax H3 pi-H3").replace(
            "-BaseModel UETrack", f"-BaseModel {MENU_NAME}"
        )
        for line in _code(UETRACK_BAT.read_bytes().decode("ascii"))
    ]
    assert code == uetrack


# --------------------------------------------------------------------------- #
# install_model.ps1
# --------------------------------------------------------------------------- #


def test_install_model_keeps_its_bom_and_knows_the_menu():
    data = INSTALL_MODEL.read_bytes()
    assert data.startswith(b"\xef\xbb\xbf")
    text = data.decode("utf-8-sig")
    assert f"$PiH3MenuName = '{MENU_NAME}'" in text
    for ident in PI_IDS:
        assert f"'{ident}'" in text
    # The bat's -BaseModel is the name the script tests for.
    assert re.findall(r"-BaseModel (\S+)", BAT.read_bytes().decode("ascii")) == [MENU_NAME]


def test_the_menu_runs_before_the_lock_and_the_transcript():
    text = INSTALL_MODEL.read_text(encoding="utf-8-sig")
    menu = text.index("$BaseModel = Select-PiH3Version")
    assert menu < text.index("Set-Content -LiteralPath $LockFile")
    assert menu < text.index("Start-Transcript")
    assert menu < text.index("$plan = Get-BaseModelPlan -Id $BaseModel")


def test_the_menu_maps_one_and_two_to_the_descriptor_ids():
    body = _function(INSTALL_MODEL.read_text(encoding="utf-8-sig"), "Select-PiH3Version")
    assert "Read-Host" in body
    returned = re.findall(r"if \(\$choice -eq '([12])'[^)]*\) \{ return '([^']+)' \}", body)
    assert returned == [("1", "MiniMaxH3-pi-H3-v1.0"), ("2", "MiniMaxH3-pi-H3-v1.5")]


def test_the_menu_ids_are_the_opt_in_descriptor_ids():
    ids = _manifest_ids()
    assert {ids[name] for name in PI_MANIFESTS} == PI_IDS
    # The menu name has no descriptor of its own.
    assert MENU_NAME.lower() not in {ident.lower() for ident in ids.values()}
    # IsPiH3 (Get-BaseModelPlan) matches both ids and nothing else shipped.
    text = INSTALL_MODEL.read_text(encoding="utf-8-sig")
    (pattern,) = re.findall(r"-like '([^']+)'", _function(text, "Get-BaseModelPlan"))
    assert {ident for ident in ids.values() if fnmatch.fnmatchcase(ident.lower(), pattern.lower())} == PI_IDS
    # install_ltx.ps1 builds the H3 venv only for an exact (case-insensitive)
    # 'MiniMaxH3' id, which neither pi-H3 id is.
    assert "if ($foundIds -contains 'MiniMaxH3') {" in INSTALL_LTX.read_text(encoding="utf-8-sig")
    assert all(ident.lower() != "minimaxh3" for ident in PI_IDS)


# --------------------------------------------------------------------------- #
# install_ltx.ps1's assets rule
# --------------------------------------------------------------------------- #


def test_assets_are_checked_against_every_manifest_and_the_rest_against_their_own():
    text = INSTALL_LTX.read_text(encoding="utf-8-sig")
    loader = _function(text, "Import-ModelManifests")
    # Every file is parsed and the cross-manifest set built before any validation.
    assert loader.index("ConvertFrom-Json") < loader.index("$allFilePaths = @{}")
    assert loader.index("$allFilePaths = @{}") < loader.index("Test-ManifestShape -Manifest")
    assert "-AllFilePaths $allFilePaths" in loader
    shape = _function(text, "Test-BaseModelShape")
    assert "$AllFilePaths.ContainsKey($val)" in shape
    assert "does not match any downloads[].files[].path in any manifest -- descriptor drift." in shape
    assert "$filePaths.ContainsKey([string] $cat.default_file)" in shape
    assert "$filePaths.ContainsKey($kwPath)" in shape
    # $AllFilePaths is used by the assets rule only.
    assert shape.count("$AllFilePaths.ContainsKey(") == 1

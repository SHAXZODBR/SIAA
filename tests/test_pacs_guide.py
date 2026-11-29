"""The archive (PACS) set-up guide, the two files it tells IT to copy, and what the installer ships.

The guide was written from a rehearsal with a real Orthanc; these guards keep it true to the code:
every variable, file, setting and on-screen message it quotes must exist where it says.
"""

import fnmatch
import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
DOCS = REPO / "docs"
PACS = REPO / "packaging" / "pacs"
LANGS = ("en", "ru")
ENV_VARS = ("SENTINEL_ORTHANC", "ORTHANC_URL", "ORTHANC_USER", "ORTHANC_PASSWORD",
            "SENTINEL_SERVICE_USER", "SENTINEL_SERVICE_PASSWORD", "SENTINEL_DEFAULT_LANGUAGE")


def _guide(lang: str) -> str:
    return (DOCS / f"pacs_setup_guide_{lang}.md").read_text(encoding="utf-8")


def _example() -> dict:
    return json.loads((PACS / "orthanc_gateway.example.json").read_text(encoding="utf-8"))


def test_both_languages_have_the_same_structure():
    shape = {lang: (len(re.findall(r"^## ", _guide(lang), re.M)), len(re.findall(r"^\|", _guide(lang), re.M)),
                    _guide(lang).count("```")) for lang in LANGS}
    assert shape["en"] == shape["ru"], shape
    assert shape["en"][0] == 9


@pytest.mark.parametrize("lang", LANGS)
def test_every_variable_in_the_guide_is_read_by_the_code(lang):
    code = (REPO / "src" / "inference" / "orthanc_watcher.py").read_text(encoding="utf-8") \
        + (REPO / "src" / "inference" / "server.py").read_text(encoding="utf-8")
    text = _guide(lang)
    for name in ENV_VARS:
        assert f"`{name}`" in text, (lang, name)
        assert name in code, name
    # nothing else that looks like one of our variables
    quoted = set(re.findall(r"`((?:SENTINEL|ORTHANC)_[A-Z_]+)`", text))
    assert quoted <= set(ENV_VARS), quoted - set(ENV_VARS)


def test_example_gateway_configuration_is_locked_down():
    cfg = _example()
    assert cfg["AuthenticationEnabled"] is True and cfg["RemoteAccessAllowed"] is False
    assert cfg["DicomAlwaysAllowStore"] is False
    assert cfg["DicomCheckCalledAet"] is True and cfg["DicomCheckModalityHost"] is True
    assert cfg["DicomAet"] == "SENTINEL" and cfg["DicomPort"] == 4242 and cfg["HttpPort"] == 8042
    assert cfg["StableAge"] == 60 and cfg["MaximumStorageSize"] > 0
    assert list(cfg["RegisteredUsers"]) == ["sentinel"]
    assert "CHANGE-ME" in cfg["RegisteredUsers"]["sentinel"]          # a placeholder the server refuses
    assert cfg["LuaScripts"] == ["C:\\Orthanc\\forward_reports.lua"]


def test_forwarding_rule_and_example_name_the_archive_alike():
    lua = (PACS / "forward_reports.lua").read_text(encoding="utf-8")
    assert "function OnStoredInstance(instanceId, tags, metadata, origin)" in lua
    assert "origin['RequestOrigin'] == 'RestApi' and tags['Modality'] == 'DOC'" in lua
    name = re.search(r"SendToModality\(instanceId, '([A-Z]+)'\)", lua).group(1)
    assert name in _example()["DicomModalities"]
    for lang in LANGS:
        assert f"`{name}`" in _guide(lang), lang


@pytest.mark.parametrize("lang", LANGS)
def test_settings_and_files_named_in_the_guide_exist(lang):
    text, cfg = _guide(lang), _example()
    for key in ("RegisteredUsers", "DicomModalities", "StorageDirectory", "IndexDirectory", "MaximumStorageSize",
                "RemoteAccessAllowed", "AuthenticationEnabled", "DicomAlwaysAllowStore", "DicomCheckCalledAet",
                "DicomCheckModalityHost", "StableAge", "LuaScripts"):
        assert f"`{key}" in text and key in cfg, (lang, key)
    for name in ("orthanc_gateway.example.json", "forward_reports.lua"):
        assert name in text and (PACS / name).is_file(), (lang, name)
    assert "orthanc_watcher_state.json" in text
    assert "`/pacs/status`" in text or "/pacs/status`" in text


def test_messages_quoted_in_the_guide_are_the_ones_the_application_shows():
    quotes = {"en": ("New studies received", "Signed report sent to PACS", "PACS: online"),
              "ru": ("Получены новые исследования", "Подписанный отчёт отправлен в PACS", "PACS: в сети")}
    for lang, strings in quotes.items():
        dictionary = (REPO / "desktop-app" / "src" / "i18n" / f"{lang}.ts").read_text(encoding="utf-8")
        text = _guide(lang)
        for s in strings[:2]:
            assert s in dictionary and s in text, (lang, s)
        label, word = strings[2].split(" ", 1)
        assert f"'status.pacs': '{label}'" in dictionary and f"'common.online': '{word}'" in dictionary
        assert strings[2] in text
    watcher = (REPO / "src" / "inference" / "orthanc_watcher.py").read_text(encoding="utf-8")
    server = (REPO / "src" / "inference" / "server.py").read_text(encoding="utf-8")
    for fragment in ("HTTP 401 (check ORTHANC_USER/ORTHANC_PASSWORD)", "inference login rejected: HTTP",
                     "demo-limited (HTTP 402)"):
        assert fragment.split(" 401")[0] in watcher or fragment in watcher, fragment
    assert "the gateway still has the example password" in server
    assert "SIAA AI-assisted report (signed)" in (REPO / "src" / "utils" / "dicom_export.py").read_text(encoding="utf-8")


def test_the_interface_asks_its_own_server_about_the_link():
    api = (REPO / "desktop-app" / "src" / "services" / "api.ts").read_text(encoding="utf-8")
    body = api[api.index("export async function checkOrthancHealth"):api.index("export async function getOrthancStudies")]
    assert "inferenceAPI.get('/pacs/status'" in body and "in_process_connected === true" in body
    assert "orthancAPI" not in body                       # a secured gateway would answer 401 to the interface


# ─── what the installer copies onto a clinic PC ──────────────────────────────

def _extra_resources() -> list:
    return json.loads((REPO / "desktop-app" / "package.json").read_text(encoding="utf-8"))["build"]["extraResources"]


def _shipped_docs() -> set:
    entry = next(e for e in _extra_resources() if e.get("to") == "docs")
    include = [p for p in entry["filter"] if not p.startswith("!")]
    exclude = [p[1:] for p in entry["filter"] if p.startswith("!")]
    names = [p.name for p in DOCS.glob("*.md")]
    return {n for n in names if any(fnmatch.fnmatch(n, p) for p in include)
            and not any(fnmatch.fnmatch(n, p) for p in exclude)}


def test_internal_documents_are_not_installed_on_a_clinic_pc():
    shipped = _shipped_docs()
    for name in shipped:
        head = (DOCS / name).read_text(encoding="utf-8")[:600].lower()
        assert "vendor staff only" not in head and "только для сотрудников поставщика" not in head, name
        assert "founder" not in head, name
    assert not any(n.startswith(("vendor_provisioning_", "release_runbook_", "windows_laptop_test_")) for n in shipped)


def test_documents_a_clinic_needs_are_installed():
    shipped = _shipped_docs()
    for stem in ("user_manual", "admin_install_guide", "intended_use", "pilot_evaluation_protocol"):
        for lang in ("en", "ru", "uz"):
            assert f"{stem}_{lang}.md" in shipped
    assert {"pacs_setup_guide_en.md", "pacs_setup_guide_ru.md", "README.md"} <= shipped


def test_gateway_files_are_installed_where_the_guide_says():
    assert {"from": "../packaging/pacs", "to": "pacs"} in _extra_resources()
    for lang in LANGS:
        assert "<install>\\resources\\pacs\\" in _guide(lang)

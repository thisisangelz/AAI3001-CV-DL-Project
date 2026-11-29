"""Bounded UI contract/configuration check using development dependencies.

No model weights, inference, network install or external service is used.
"""
from pathlib import Path
import importlib.util
import json
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/readme_support/verification.json"
sys.path.insert(0, str(ROOT / "UI"))
dependency_source = "installed package"
if importlib.util.find_spec("imageio_ffmpeg") is None:
    package = ROOT / ".venv/viewer_check_deps/imageio_ffmpeg"
    if not (package / "__init__.py").is_file():
        raise SystemExit("imageio_ffmpeg unavailable; no dependency installed by this check")
    spec = importlib.util.spec_from_file_location("imageio_ffmpeg", package / "__init__.py", submodule_search_locations=[str(package)])
    module = importlib.util.module_from_spec(spec)
    sys.modules["imageio_ffmpeg"] = module
    spec.loader.exec_module(module)
    dependency_source = "existing .venv/viewer_check_deps/imageio_ffmpeg; loaded only this real package, not its unrelated packages"

suite = unittest.defaultTestLoader.discover(str(ROOT / "UI"), pattern="test_dashboard.py")
outcome = unittest.TextTestRunner(verbosity=1).run(suite)
import app
payload = app.configuration()
assert (ROOT / "UI/static/index.html").is_file()
api = {"detector_entries": len(payload["detectors"]), "classifier_entries": len(payload["classifiers"]),
       "scope": "direct configuration handler invocation, not HTTP/ASGI server"}

data = json.loads(REPORT.read_text(encoding="utf-8")) if REPORT.exists() else {}
data["application_checks"] = {
    "python": sys.version.split()[0], "dependency_source": dependency_source,
    "tests": outcome.testsRun, "failures": len(outcome.failures), "errors": len(outcome.errors),
    "configuration_handler": api, "actual_tcp_server_or_browser_upload_verified": False,
    "real_model_inference_verified": False, "fresh_dependency_install_verified": False,
    "asgi_testclient_attempt": "did not complete in this mixed development environment; interrupted; no successful HTTP claim",
}
REPORT.parent.mkdir(parents=True, exist_ok=True)
REPORT.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(data["application_checks"], indent=2))
if not outcome.wasSuccessful():
    raise SystemExit(1)

"""Check the plugin of FreeMoCap from its zip, as a user gets it. pytest does not collect this file, because CI does not
have the environment of the plugin. First make the models, and install the plugin from the zip:

    uv run --project export-env --no-sync python tests/check_convert.py temp/check-convert
    uv run --no-sync python -m freemocap_plugin_kit.pack plugin temp/plugin
    <unpack the zip in temp/plugin/install>
    uv sync --frozen --no-dev --project temp/plugin/install

Then run this file with a Python that has `freemocap-plugin-kit` and the skellytracker of FreeMoCap. The commit of
skellytracker in the `pyproject.toml` of this repository can be too old for the test host. `case` is the name of one case:

    <python> tests/check_plugin.py temp/plugin/install temp/check-convert/runs [case ...]

The online account is a server of this file on this computer. No key and no request goes to Ultralytics.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml
from freemocap_plugin_kit.test_host import ScriptedAnswers, try_plugin

KEY, SIGNATURE = "ul_" + "0a" * 20, "signature-of-the-address"
PIPELINE = {
    "schema_version": "2.0.0-alpha.3",
    "pipeline_id": "yolox-rtmw-wholebody",
    "name": "YOLOX+RTMW",
    "source": {"name": "skellytracker", "version": "2.0.0"},
    "nodes": [
        {
            "id": "person",
            "type": "onnx_model",
            "inputs": {"image": "frame.image"},
            "params": {"key": "yolox-person@openmmlab-exporter", "size": "m", "sidecar_sha256": "0" * 64,
                       "object_decode": {"nms": {"post_nms_top_k": 1}}},
        },
        {
            "id": "wholebody",
            "type": "onnx_model",
            "inputs": {"image": "frame.image", "boxes": "person.boxes"},
            "params": {"key": "rtmw-wholebody133@openmmlab-exporter", "size": "l-256"},
        },
    ],
    "outputs": {"wholebody": "wholebody.keypoints", "boxes": "person.boxes"},
}  # fmt: skip
INSTALLED = {
    "models": [
        {"key": "yolox-person@openmmlab-exporter", "name": "YOLOX", "roles": ["object_detector"], "sizes": ["m"]},
        {"key": "rtmw-wholebody133@openmmlab-exporter", "name": "RTMW", "roles": ["keypoint_detector"], "sizes": ["l-256"]},
    ],
    "pipelines": [{"key": "yolox-rtmw-wholebody@skellytracker", "name": "YOLOX+RTMW", "description": "", "pipeline": PIPELINE}],
}


class Platform(BaseHTTPRequestHandler):
    """The five calls of Ultralytics Platform that the plugin makes, in the form of its openapi.json."""

    checkpoint = b""

    def do_GET(self) -> None:
        path = self.path.partition("?")[0]
        self.server.seen.append((path, self.headers.get("Authorization")))
        if path == "/bucket/mouse.pt":
            return self.reply(200, self.checkpoint)
        if self.headers.get("Authorization") != f"Bearer {KEY}":
            return self.reply(401, {"error": "Invalid API key"})
        model = {"id": "1", "owner": "some-user", "project": "mice", "visibility": "private", "baseModel": "yolov10n.pt"}
        address = f"http://127.0.0.1:{self.server.server_port}/bucket/mouse.pt?X-Amz-Signature={SIGNATURE}"
        replies = {
            "/v1/account/summary": {"username": "some-user", "name": "Some User", "teams": [
                {"userId": "2", "username": "lab-team", "fullName": "The lab", "plan": "pro", "region": "us", "role": "viewer"},
                {"userId": "3", "username": "closed", "plan": "pro", "region": "us", "role": "viewer", "deniedReason": "plan"}]},
            "/v1/projects/lab-team": {"total": 2, "region": "us", "projects": [
                {"project": "mice", "name": "Mice", "modelCount": 2}, {"project": "empty", "name": "Empty", "modelCount": 0}]},
            "/v1/models/lab-team/mice": {"region": "us", "models": [
                {**model, "model": "mouse", "name": "Mouse", "task": "detect", "status": "completed"},
                {**model, "model": "mask", "name": "Mask", "task": "segment", "status": "completed"}]},
            "/v1/models/lab-team/mice/mouse/files": {"files": [{"name": "mouse.pt", "size": len(self.checkpoint), "downloadUrl": address}]},
        }  # fmt: skip
        self.reply(200, replies[path]) if path in replies else self.reply(404, {"error": "Not found"})

    def reply(self, code: int, body) -> None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/octet-stream" if isinstance(body, bytes) else "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_) -> None:
        pass


def python_of(folder: Path) -> Path:
    return folder / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def launch(folder: Path, answers: list[dict], work: Path, **more):
    script = ScriptedAnswers({"answers": answers, **more})
    with (work / "log.txt").open("w+b") as log:
        outcome = try_plugin(folder, script, python=str(python_of(folder)), work_folder=work / "work",
                             data_folder=work / "data", log=log)  # fmt: skip
        log.seek(0)
        text = log.read().decode("utf-8", "replace")
    for kind, what in script.shown:
        if kind != "progress":
            print(f"  {kind:8} {what}")
    print(f"  {outcome.kind}: {outcome.keys or outcome.message}")
    if outcome.kind == "failed" and "Traceback" in text:
        print(text)
    if outcome.kind == "imported":
        assert not (advice := [what for kind, what in script.shown if kind == "advice"]), advice
    return outcome, script, text


def results(work: Path) -> tuple[dict, dict | None]:
    (sidecar,) = (work / "work/ultralytics").glob("*/*.yaml")
    pipelines = list((work / "work/pipelines").glob("*.yaml"))
    return yaml.safe_load(sidecar.read_text("utf-8")), yaml.safe_load(pipelines[0].read_text("utf-8")) if pipelines else None


def case_folder(install: Path, runs: Path, work: Path) -> None:
    """A folder with no project, then a pose model with its own names."""
    run = str(runs / "yolo26n-pose")
    outcome, script, _ = launch(install, [{"choice": "folder"}, {"folder": str(runs)}, {"folder": run}, {"name": "My mouse"}], work)
    assert outcome.kind == "imported", outcome
    assert "weights/best.pt" in str([what["errors"] for kind, what in script.shown if kind == "screen"])
    assert any(kind == "picture" for kind, _ in script.shown)
    sidecar, pipeline = results(work)
    assert sidecar["keypoint"]["point_names"] == ["snout", "left_ear", "tail"] and sidecar["license"]["model"]["id"] == "AGPL-3.0-only"
    assert pipeline["nodes"][0]["params"] == {"key": "my-mouse@ultralytics==1.0.0", "size": "160x160"}


def case_file(install: Path, runs: Path, work: Path) -> None:
    """A box model, a taken name, a copy of an installed pipeline, and a picture of the user with a path that is not ASCII."""
    picture = work / "Bild é 鼠.jpg"
    shutil.copy(next(install.glob(".venv/**/ultralytics/assets/zidane.jpg")), picture)
    answers = [{"choice": "file"}, {"file": str(runs / "yolo26n/weights/best.pt")},
               {"choice": INSTALLED["pipelines"][0]["key"]}, {"choice": 1}, {"name": "Taken"}, {"name": "Finder", "picture": str(picture)}]  # fmt: skip
    # skellytracker checks a pipeline only when it has each model, so this case checks the content here.
    outcome, _, _ = launch(install, answers, work, taken_names=["taken"], **INSTALLED)
    sidecar, pipeline = results(work)
    assert sidecar["object"]["classes"] == ["mouse", "no"], outcome
    person, wholebody = pipeline["nodes"]
    assert person["params"] == {"key": "finder@ultralytics==1.0.0", "size": "160x160", "object_decode": {"keep_classes": ["no"]}}
    assert wholebody == PIPELINE["nodes"][1] and pipeline["name"] == "Finder"
    assert outcome.kind == "imported", outcome


def case_account(install: Path, runs: Path, work: Path) -> None:
    """No key, a wrong key, then a model of a team. The key and the signed address must not leak."""
    Platform.checkpoint = (runs / "yolov10n/weights/best.pt").read_bytes()
    server = ThreadingHTTPServer(("127.0.0.1", 0), Platform)
    server.seen = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    # The product has no setting for another address, so a copy of the module gets it.
    module = install / "ultralytics_plugin/account.py"
    original = module.read_text(encoding="utf-8")
    changed = original.replace("https://api.ultralytics.com", f"http://127.0.0.1:{server.server_port}").replace('"https://"', '"http://"')
    assert changed.count("http://") == 2
    module.write_text(changed, encoding="utf-8", newline="\n")
    try:
        answers = [{"choice": "account"}, {}, {"open_page": True}, {"key": "ul_wrong"}, {"key": f" {KEY} "}, {"choice": "lab-team"},
                   {"choice": "mice"}, {"choice": "mouse"}, {}]  # fmt: skip
        outcome, script, log = launch(install, answers, work)
    finally:
        module.write_text(original, encoding="utf-8", newline="\n")
        server.shutdown()
    assert outcome.kind == "imported", outcome
    assert KEY not in log + str(script.shown) and SIGNATURE not in log + str(script.shown)
    assert ("/bucket/mouse.pt", None) in server.seen, "the key went to the download server"
    left = [path for path in work.rglob("*") if path.is_file() and KEY.encode() in path.read_bytes()]
    assert not left, f"the key is in {left}"
    assert results(work)[1] is None


def case_names(install: Path, runs: Path, work: Path) -> None:
    """A pose model with only numbers for its keypoints."""
    code = ("import sys, os; os.environ['ULTRALYTICS_SAFE_LOAD'] = 'true'; import torch; from ultralytics import YOLO\n"
            "m = YOLO(sys.argv[1]); m.ckpt['model'].kpt_names = {i: list('012') for i in range(2)}; m.ckpt['ema'] = None\n"
            "torch.save(m.ckpt, sys.argv[2])")  # fmt: skip
    unnamed = work / "unnamed.pt"
    subprocess.run([python_of(install), "-c", code, runs / "yolo26n-pose/weights/best.pt", unnamed], check=True,
                   env={**os.environ, "YOLO_CONFIG_DIR": str(work)})  # fmt: skip
    answers = [{"choice": "file"}, {"file": str(unnamed)}, {"points": ["left ear", "left_ear", "tail"]},
               {"points": ["nose", "left ear", "tail"]}, {}]  # fmt: skip
    outcome, script, _ = launch(install, answers, work)
    assert outcome.kind == "imported" and "More than one point" in str(script.shown), outcome
    assert results(work)[0]["keypoint"]["point_names"] == ["nose", "left_ear", "tail"]


def case_refused(install: Path, runs: Path, work: Path) -> None:
    outcome, _, _ = launch(install, [{"choice": "folder"}, {"folder": str(runs / "yolo11n")}], work)
    assert outcome.kind == "failed" and "needs NMS" in outcome.message, outcome


def main(install: Path, runs: Path, chosen: list[str]) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    cases = {name.removeprefix("case_"): case for name, case in globals().items() if name.startswith("case_")}
    for name in chosen or cases:
        print(f"{name}: {cases[name].__doc__ or 'a model that needs NMS'}")
        with tempfile.TemporaryDirectory(prefix="é 鼠 ", ignore_cleanup_errors=True) as work:
            cases[name](install, runs, Path(work))
    print("all checks passed")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3:])

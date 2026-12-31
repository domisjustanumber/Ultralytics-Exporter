# Ultralytics Exporter

This repository brings models of [Ultralytics](https://github.com/ultralytics/ultralytics) into
[FreeMoCap](https://github.com/freemocap/freemocap). It has two parts:

- **The FreeMoCap plugin** converts a model that you trained.
- **The exporter** converts the YOLO26 detect and pose models that Ultralytics publishes.

The two parts use the same convert step. The end result is ONNX files and a sidecar. A sidecar is a YAML file
that tells skellytracker, the tracker of FreeMoCap, how to run the model.

This project is not a product of Ultralytics.

## The FreeMoCap plugin

**The plugin has no release yet.** The Plugins tab that installs it is also not in a release of FreeMoCap yet.

The plugin converts a YOLO26 or YOLOv10 model that finds boxes (detect) or keypoints (pose). It takes the model from:

- a training folder on your computer;
- a `.pt` file;
- your Ultralytics account. The plugin sends your API key only to Ultralytics, and does not save it.

The plugin compares the converted model with the original on one picture. When the full-precision model does not
agree with the original, the plugin imports nothing.

A pose model gets its own pipeline. A detect model finds only boxes, so it needs a pipeline that FreeMoCap has already.

| Need | Value |
|---|---|
| System | Windows or Linux, 64-bit (x86-64) |
| Disk space | About 1.1 GB on Windows, 1.6 GB on Linux |
| Graphics card | Not necessary |

To make the zip of the plugin from this repository, run:

```
uv run python -m freemocap_plugin_kit.pack plugin temp/plugin
```

## The exporter

You need Windows, 64-bit (x86-64), and [uv](https://docs.astral.sh/uv/). Put the checkpoint `yolo26n.pt` of Ultralytics in a folder.
Then run:

```
uv sync --project export-env
uv run --project export-env --no-sync python -m ultralytics_exporter.export.raw_export --family yolo26_detect --checkpoints <folder> --out temp/raw --sizes n --batches 3
```

This command writes two ONNX files, one in full precision (`fp32`) and one in half precision (`fp16`). It writes no
sidecar: `ultralytics_exporter/sidecar/writer.py` writes the sidecar of all sizes.

The sizes are `n`, `s`, `m`, `l` and `x`. For the pose models, use `--family yolo26_pose` and the `-pose.pt` checkpoints.

The ONNX files are not in this repository. The sidecars of the exported models are in [`exports/`](exports/).

## Work on this repository

```
uv sync
uv run pre-commit install
uv run pytest
```

[`AGENTS.md`](AGENTS.md) has the rules of this repository, and [`decisions/`](decisions/README.md) has the reason for
each decision.

## License

The code has the license [AGPL-3.0](LICENSE). Ultralytics puts the models that its library trains under the same
license. If you share a converted model, the terms of that license apply to you.

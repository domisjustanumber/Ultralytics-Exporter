# 6A63 — A checkpoint gives only numbers and names, and the exporter makes the network new

**Status:** accepted, 2026-12-30 (agent, after a request of the session that makes the plugin releases). It replaces item 1 of
[ADR-GD3E](GD3E-a-model-of-a-user-opens-no-address-and-no-file.md) and item 2 of
[ADR-8XSC](8XSC-one-convert-step-for-published-and-user-models.md).

## Decision

1. The exporter does not use the safe load of ultralytics. `ultralytics_exporter/export/checkpoint.py` reads the file with
   `torch.load` and `weights_only=True`. Each class and each function that the file names becomes an inert object, which only
   keeps its data.
2. It takes from the file the layer list, the weights, the class names, the keypoint names and the image size. The layer list and
   the names can hold only text, numbers, lists and dicts.
3. Ultralytics makes a new network from the layer list, and each weight must fit. The layers must be on a list in this
   repository.
4. Published checkpoints use the same step. Only these also give the name of their dataset, which their ONNX files record.
5. Ultralytics downloads nothing in this process, as before.

## Reason

- The safe load of ultralytics gives back the model object of the file. A trial with prepared files showed that a hook of the
  file was called when the model ran, and that a replaced `forward` stayed in the model. The hook could be only a permitted class,
  so no code of an attacker ran. But nobody can show that no chain of permitted classes does harm.
- The layer `TorchVision` downloads weights through `torch.hub`, which the stop of ADR-GD3E did not cover.
- With new objects, a list of forbidden things is not necessary.

## Consequences

- A model whose weights do not fit the network of the pinned ultralytics is refused, for example a pruned model.
- A model with a layer of the user is refused. Before, the safe load refused it too.
- A new release of ultralytics can add a layer. Then add it to `LAYERS`.

## Evidence

- `tests/check_convert.py` has a prepared file for each way. No file ran code, and none opened a file or an address.
- Size n of the two published models, and three models that the check trains (YOLO26 detect, YOLO26 pose, YOLOv10): each ONNX file
  is the same as before the change, without the date.
- The 10 published checkpoints and the 2 test models from a real Ultralytics account load.

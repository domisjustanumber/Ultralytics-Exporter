# GD3E — A model of a user opens no address and no file, and the plugin uses the shared kit

**Status:** accepted, 2026-12-30 (agent, after a strict review and a consistency review that the user asked for; the user
did not decide the details).

## Decision

1. `load` of `ultralytics_exporter/export/convert.py` stops each download of ultralytics for the whole process. While it
   opens a checkpoint, ultralytics can read no YAML file. For a model of a user, `load` also removes the name of the
   dataset.
2. The plugin works in its scratch folder, not in its own folder. Its own folder holds the code of the next start.
3. `read_model` refuses, before the first question, a model that a later step cannot use: a class with no name, two
   classes with one name, pictures with other than 3 color channels, or an image size that is not one number.
4. A comparison with no result of the original model is not an agreement. The plugin stops and asks for another picture.
5. `freemocap_plugin_kit` has the parts that each plugin of FreeMoCap has: the ID, the point names, the question for the
   name, the places of the files, the copy of an installed pipeline, and the zip. The plugin has no second version of
   them. This changes item 1 of [ADR-VV3C](VV3C-freemocap-plugin-for-models-of-users.md): the kit makes the zip, and
   `tools/build_plugin.py` is deleted.
6. The question for the name is the last question.
7. The lock of `plugin/` covers Windows x86-64, Linux x86-64 and macOS arm64. `systems` names only a system on which
   `tests/check_plugin.py` passed. Today this is Windows.

## Reason

- The safe load of [ADR-8XSC](8XSC-one-convert-step-for-published-and-user-models.md) runs no code of a checkpoint. But a
  checkpoint can name an address as its dataset. With no class names in it, ultralytics downloaded that address into the
  current folder, which was the folder of the plugin. The address could end so that Windows saved a Python file. The next
  start could run it.
- A checkpoint can also call a permitted class with a path. On Windows this path can be on another computer, and Windows
  can then send the sign-in data of the user.
- `YOLO_OFFLINE` stops neither of the two.
- Without item 3, the user waited for the conversion and then saw a rule of the sidecar format, or no reason.

## Consequences

- When ultralytics changes the names `safe_download` or `yaml_model_load`, the stop has no effect. So `tests/check_convert.py`
  must run after each new release of ultralytics. It has a hostile file for each of the two.
- For a model with class names in other letters than ASCII, the picture shows the class numbers. Ultralytics would download
  a font for the names.

## Evidence

- The review showed the first case with a file that it made. The download was a stand-in, and the planted file ran. No user
  had the plugin, because it had no release.
- `tests/check_convert.py`, one run on Windows: each hostile and each damaged file is refused, and nothing is downloaded.
- `tests/check_plugin.py`, one run from a new installation of the zip: each case passes, with the checks of skellytracker.
- The published models YOLO26 detect n and pose n, fp32 and fp16: a new export gives the same file as before, without the
  date.
- Not tested: Linux and macOS.

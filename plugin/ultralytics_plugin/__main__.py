"""The conversation with the user. FreeMoCap starts this module."""

import contextlib
import shutil
import tempfile
from pathlib import Path

from freemocap_plugin_kit import Host, PluginError, connect, converter
from pydantic import BaseModel, DirectoryPath, Field, FilePath, SecretStr, field_validator, model_validator

from ultralytics_exporter.export.convert import configure_upstream, convert, find_checkpoint, load, read_model
from ultralytics_exporter.families import BATCH
from ultralytics_plugin.account import KEY_PAGE, Account, AccountError, KeyRefusedError
from ultralytics_plugin.describe import PLUGIN, describe, usable_points

LICENSE_NOTICE = (
    "Ultralytics puts the models that its library trains under the license AGPL-3.0. This import writes that license in the model. "
    "If you share the model, its terms apply to you."
)


class ChooseTrainingFolder(BaseModel):
    """Choose the folder that Ultralytics made for the training. It holds the folder weights with the file best.pt."""

    folder: DirectoryPath = Field(title="Training folder")

    @field_validator("folder")
    @classmethod
    def _has_checkpoint(cls, folder: Path) -> Path:
        find_checkpoint(folder)
        return folder


class ChooseModelFile(BaseModel):
    """Choose the .pt file of the model."""

    file: FilePath = Field(title="Model file")

    @field_validator("file")
    @classmethod
    def _is_checkpoint(cls, file: Path) -> Path:
        return find_checkpoint(file)


class SignInToUltralytics(BaseModel):
    """Give an API key of Ultralytics Platform. Make a key only for FreeMoCap: you can delete it there after the import.
    The key goes only to Ultralytics. It is not saved, so you give it again for the next import."""

    model_config = {"title": "Sign in to Ultralytics"}

    key: SecretStr | None = Field(None, title="API key", description="It starts with ul_.")
    open_page: bool = Field(False, title="I have no key: open the page where I can make one")

    @model_validator(mode="after")
    def _has_key(self) -> "SignInToUltralytics":
        if not self.open_page and not (self.key and self.key.get_secret_value().strip()):
            raise ValueError("Give your key, or tick the box to make one.")
        return self


def sign_in(host: Host) -> tuple[Account, dict[str, str]]:
    screen = SignInToUltralytics
    while True:
        answer = host.ask(screen)
        if answer.open_page:
            host.open_address(KEY_PAGE)
            continue
        host.progress(None, "Opening your account")
        try:
            account = Account(answer.key.get_secret_value().strip())
            return account, account.owners()
        except KeyRefusedError as error:

            class SignInAgain(SignInToUltralytics):  # not a notice: FreeMoCap shows each notice until the end
                __doc__ = f"{error} {SignInToUltralytics.__doc__}"

            screen = SignInAgain


def model_of_account(host: Host, target: Path) -> str:
    """Download a model that the user picks, and return its name."""
    account, owners = sign_in(host)
    owner = host.choose("Workspace", owners) if len(owners) > 1 else next(iter(owners))
    projects = account.projects(owner)
    if not projects:
        raise PluginError("This account has no project with a model.")
    project = host.choose("Project", projects)
    models, more = account.models(owner, project)
    if not models:
        raise PluginError("This project has no detect or pose model. FreeMoCap can use only these two.")
    if more:
        host.notice("The project has many models, and the list may not show each one. You can download a model from the website and choose its file.")
    model = host.choose("Model", models)
    account.download(owner, project, model, target, lambda done: host.progress(done, "Downloading the model"))
    return model


def get_model(host: Host, target: Path) -> str:
    """Put the checkpoint that the user chooses in `target`, and return a name for it."""
    source = host.choose(
        "Where is your model?",
        {"folder": "In a training folder on this computer", "file": "In a .pt file", "account": "In my Ultralytics account"},
        "FreeMoCap can use a YOLO26 or YOLOv10 model that finds boxes (detect) or keypoints (pose).",
    )
    if source == "account":
        return model_of_account(host, target)
    if source == "folder":
        chosen = host.ask(ChooseTrainingFolder).folder
        name = chosen.resolve().name
    else:
        chosen = host.ask(ChooseModelFile).file
        name = chosen.stem
    shutil.copy(find_checkpoint(chosen), target)
    return name


def read_picture(path: Path):
    """A picture as BGR, or None. `cv2.imread` does not open each path of Windows."""
    import cv2
    import numpy as np

    try:
        data = np.fromfile(path, np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    except (OSError, cv2.error):  # A file that another program holds, or a picture above the limit of OpenCV.
        return None


def ask_details(host: Host, suggested: str):
    class NameTheModel(BaseModel):
        """The plugin converts the model, and then compares it with the original on one picture."""

        name: str = Field(suggested[:40], title="Name", min_length=1, max_length=40)
        picture: FilePath | None = Field(
            None,
            title="A picture for the comparison",
            description="Take one that shows what the model finds. With no picture, the plugin takes a street picture of Ultralytics.",
        )

        @field_validator("name")
        @classmethod
        def _has_text(cls, name: str) -> str:
            if not name.strip():
                raise ValueError("Give a name.")
            return name.strip()

        @field_validator("picture")
        @classmethod
        def _can_read(cls, picture: Path | None) -> Path | None:
            if picture is not None and read_picture(picture) is None:
                raise ValueError("This file is not a picture that the plugin can read.")
            return picture

    return host.ask_name(NameTheModel)


def ask_points(host: Host, names: list[str]) -> list[str]:
    class NameTheKeypoints(BaseModel):
        __doc__ = f"The model has no usable names for its {len(names)} keypoints. Give one name on each line, in the order of your training data."

        points: list[str] = Field(names, title="Keypoints")

        @field_validator("points")
        @classmethod
        def _fit(cls, points: list[str]) -> list[str]:
            if len(points) != len(names):
                raise ValueError(f"The model has {len(names)} keypoints. Give {len(names)} names, one on each line.")
            return converter.point_names(points)

    return host.ask(NameTheKeypoints).points


def check(host: Host, model, files: dict[str, Path], details, image_size: int) -> dict[str, Path]:
    """Compare each file with ultralytics on one picture, show the result, and return the files that agree."""
    import cv2
    from ultralytics.utils import ASSETS

    from ultralytics_exporter.export.compare import LIMITS, NoResultError, compare

    picture = read_picture(details.picture or ASSETS / "bus.jpg")
    good = {}
    for done, (precision, file) in enumerate(files.items()):
        host.progress(0.6 + 0.15 * done, f"Comparing the {precision} model with the original")
        try:
            worst, count, shown = compare(model, file, picture, image_size, BATCH)
        except NoResultError:
            raise PluginError("The original model gives no result for this picture. Start again with another picture.") from None
        print(f"{precision}: {worst}, {count} detections")
        if all(worst[kind] <= limit for kind, limit in LIMITS[precision].items()):
            good[precision] = file
        elif precision == "fp32":
            raise PluginError("The converted model does not give the results of the original model, so nothing is imported.")
        else:
            file.unlink()
            host.notice("The half-precision file gives other results than the original, so the import has only the full-precision file.")
        if precision == "fp32":
            scale = min(1.0, 1600 / shown.shape[1])
            cv2.imwrite(str(host.work_folder / "comparison.jpg"), cv2.resize(shown, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
            host.show_picture("comparison.jpg", "Left: the original model. Right: the converted model.")
            found = f"Objects that the original finds in the picture: {count}" if count else "The original finds nothing in the picture, so its weak guesses were compared"
            host.notice(f"{found}. The converted model agrees within {worst['pixels']:.2f} pixels.")
    return good


def main() -> None:
    with connect() as host, tempfile.TemporaryDirectory(dir=host.work_folder, ignore_cleanup_errors=True) as scratch, contextlib.chdir(scratch):
        # In the scratch folder: a relative path of ultralytics must not reach the folder of the plugin, which holds code.
        configure_upstream(Path(scratch))
        checkpoint = Path(scratch, "model.pt")
        try:
            name = get_model(host, checkpoint)
        except AccountError as error:
            raise PluginError(str(error)) from None
        host.progress(None, "Reading the model")
        try:
            model = load(checkpoint)
            classes, points, image_size = read_model(model)
        except ValueError as error:
            raise PluginError(f"FreeMoCap cannot use this model: {error}") from error

        host.notice(LICENSE_NOTICE)
        if points:
            points = usable_points(points) or ask_points(host, points)
        place = None if points else converter.ask_detector_place(host, classes)
        details = ask_details(host, name)

        host.progress(0.1, "Converting the model")
        model_id = converter.model_id(details.name)
        size = f"{image_size}x{image_size}"
        folder = converter.model_folder(host.work_folder, PLUGIN, model_id)
        files, _ = convert(checkpoint, folder, f"{model_id}-{size}", image_size=image_size)
        files = check(host, model, files, details, image_size)

        host.progress(0.95, "Writing the files")
        host.done(**describe(host.work_folder, details.name, files, size, points, place))


if __name__ == "__main__":
    main()

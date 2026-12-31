"""The models of a user on Ultralytics Platform, with the client that Ultralytics publishes.

The client sends the key only to `API`. The plugin never stores it and never writes it in the log.
"""

import re
from collections.abc import Callable
from pathlib import Path

import httpx2
from ultralytics_platform import APIConnectionError, APIError, Platform

API = "https://api.ultralytics.com"
KEY_PAGE = "https://platform.ultralytics.com/settings?tab=api-keys"
TASKS = ("detect", "pose")
MOST_PROJECTS, MOST_MODELS = 500, 100  # The largest `limit` of the two lists. The API has no second page.


class AccountError(Exception):
    """A sentence for the user."""


class KeyRefusedError(AccountError):
    """The user must give another key."""


class Account:
    def __init__(self, key: str) -> None:
        # A header takes no other character, and the error of the client would show the key in the log.
        if not re.fullmatch(r"ul_\w+", key, re.ASCII):
            raise KeyRefusedError("This is not a key of Ultralytics. A key starts with ul_.")
        self._client = Platform(api_key=key, base_url=API)

    def _call(self, method: Callable, *path: str, **query: int) -> dict:
        try:
            reply = method(*path, **query)
        except APIConnectionError:
            raise AccountError("Ultralytics did not answer. Check the internet connection, and try again.") from None
        except APIError as error:
            if error.status_code == 401:
                raise KeyRefusedError("Ultralytics refused the key. Copy the complete key, or make a new one.") from None
            reason = error.json.get("error", "") if isinstance(error.json, dict) else ""
            raise AccountError(f"Ultralytics refused the request (code {error.status_code}). {str(reason)[:200]}".strip()) from None
        if not isinstance(reply, dict):  # For example the sign-in page of a company network.
            raise AccountError("The answer did not come from Ultralytics. Check if this network needs a sign-in, and try again.")
        return reply

    def owners(self) -> dict[str, str]:
        """The user and the teams that this key can open: the name in an address, and the name for people."""
        me = self._call(self._client.account.summary)
        teams = {team["username"]: team.get("fullName", team["username"]) for team in me["teams"] if not team.get("deniedReason")}
        return {me["username"]: me["name"] or me["username"], **teams}

    def projects(self, owner: str) -> dict[str, str]:
        found = self._call(self._client.projects.list, owner, limit=MOST_PROJECTS)["projects"]
        return {project["project"]: f"{project['name']} ({project['modelCount']} models)" for project in found if project["modelCount"]}

    def models(self, owner: str, project: str) -> tuple[dict[str, str], bool]:
        """The detect and pose models of a project, and True when the project can have more than this list."""
        found = self._call(self._client.models.list, owner, project, limit=MOST_MODELS)["models"]
        texts = {}
        for model in found:
            if model.get("task") in TASKS:
                facts = [model["task"], model.get("baseModel"), None if model["status"] == "completed" else model["status"]]
                texts[model["model"]] = f"{model['name']} ({', '.join(fact for fact in facts if fact)})"
        return texts, len(found) == MOST_MODELS

    def download(self, owner: str, project: str, model: str, target: Path, progress: Callable[[float], None]) -> None:
        """Write the checkpoint of a model to `target`."""
        files = self._call(self._client.models.files, owner, project, model)["files"]
        checkpoints = [file for file in files if file["name"].endswith(".pt")]
        if not checkpoints:
            raise AccountError("This model has no .pt file on Ultralytics. Its training did not end, or it has no weights.")
        file = next((file for file in checkpoints if file["name"] == f"{model}.pt"), checkpoints[0])
        if not file["downloadUrl"].startswith("https://"):
            raise AccountError("Ultralytics gave a download address that is not safe.")
        done, size = 0, int(file["size"])
        try:
            # The address has its own signature. It is on another server, so this request has no key.
            with httpx2.stream("GET", file["downloadUrl"], timeout=60) as reply, target.open("wb") as out:
                reply.raise_for_status()
                for part in reply.iter_bytes(1 << 20):
                    done += len(part)
                    if done > size:
                        break
                    out.write(part)
                    progress(done / size)
        except httpx2.HTTPError:
            # No detail: the error holds the signed address.
            raise AccountError("The download stopped. Start the plugin again.") from None
        if done != size:
            raise AccountError("The downloaded file does not have the size that Ultralytics gives. Start the plugin again.")

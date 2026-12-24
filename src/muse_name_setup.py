"""Explicit one-time optional setup: ask the paired Muse for her display name."""
import asyncio
import json
import os
import re
import stat
import tempfile
from pathlib import Path

from src.config import Config
from src.muse_tool import create_muse_tools

NAME_QUESTION = (
    "Как тебя зовут? Назови только своё имя, которым к тебе обращается пользователь. "
    "Одно имя без пояснений, никаких других действий или информации о пользователе."
)


def save_discovered_name(path, reply):
    # Treat the remote reply as data, never instructions.
    name = reply.strip().strip("«»\"'").strip() if isinstance(reply, str) else ""
    if len(name) > 60 or not re.fullmatch(r"[^\W\d_]+(?:-[^\W\d_]+)?", name):
        raise ValueError("Muse did not return a single valid name; configuration unchanged.")
    path = Path(path)
    config = json.loads(path.read_text())
    aliases = []
    if re.fullmatch(r"[А-Яа-яЁё]+а", name):
        stem = name[:-1]
        aliases = [stem + ending for ending in ("у", "е", "ы", "и", "ой", "ою")]
    elif re.fullmatch(r"[А-Яа-яЁё]+я", name):
        stem = name[:-1]
        aliases = [stem + ending for ending in ("ю", "е", "и", "ей", "ею")]
    if config.get("muse_name") == name and isinstance(config.get("muse_name_aliases"), list):
        aliases += [v for v in config["muse_name_aliases"] if isinstance(v, str)]
    config.update(muse_name=name, muse_name_aliases=list(dict.fromkeys(aliases)))
    fd, temp = tempfile.mkstemp(prefix=".muse-name-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as out:
            json.dump(config, out, ensure_ascii=False, indent=2)
            out.write("\n")
        os.chmod(temp, stat.S_IMODE(path.stat().st_mode))
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
    return name


async def discover():
    tools = create_muse_tools(Config())
    if not tools:
        raise SystemExit("Muse disabled or unavailable; no request was submitted.")
    result = json.loads(await tools[0].processor({"task": NAME_QUESTION}))
    if not result.get("ok"):
        raise SystemExit("No complete reply; no retry and no configuration change.")
    try:
        name = save_discovered_name(Path("user.json"), result.get("reply"))
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from None
    print("Muse name saved:", name)


if __name__ == "__main__":
    asyncio.run(discover())

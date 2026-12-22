"""Shared Live tools whose results must be computed at the time of the request."""
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def local_time_value(timezone=""):
    try:
        now = datetime.now(ZoneInfo(timezone)) if timezone else datetime.now().astimezone()
    except (ValueError, ZoneInfoNotFoundError):
        now = datetime.now().astimezone()
    return {"local_datetime": now.isoformat(timespec="seconds"),
            "timezone": str(now.tzinfo), "weekday": now.strftime("%A")}


def current_time_tool(timezone=""):
    from .ai_models_with_tools import Tool

    async def get_time(_args):
        return local_time_value(timezone)

    return Tool(name="current_local_time", description=(
        "Get the exact current local date, weekday, time, and UTC offset. "
        "Use this whenever the user asks for current time/date or needs a time-relative action. "
        "Never rely on the timestamp in the initial system prompt."),
        iterative=False, parameters=[], required=[], processor=get_time)

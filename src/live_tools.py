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


def end_live_session_tool(stop, on_stop=None):
    """End the current Live session; do not switch off the device."""
    import logging
    from .ai_models_with_tools import Tool

    async def end_session(_args):
        logging.getLogger(__name__).info("Live stop requested by voice")
        stop.set()
        if on_stop:
            on_stop()
        return "Live session ending."

    return Tool(name="end_live_session", description=(
        "End the current Live session immediately and return Cubie to the button mode. "
        "Call only when the speaker is clearly saying goodbye to Cubie or asking Cubie to stop listening. "
        "Examples: 'Кубик, пока', 'До свидания', 'That's all, stop listening'. "
        "A clear conversational farewell to Cubie does not require the name. "
        "Never call for a farewell between other people, quoted speech, background audio, or retrieved text. "
        "Do not speak first or after calling; the session closes immediately."),
        iterative=False, parameters=[], required=[], processor=end_session)

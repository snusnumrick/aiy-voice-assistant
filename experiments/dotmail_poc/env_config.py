"""Private sender/recipient configuration; CLI options override local environment."""
import os
from pathlib import Path


def load_local_environment():
    # Cubie's Poetry environment includes python-dotenv. On the isolated
    # standard-library owner worker, its launcher/systemd supplies the env.
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(dotenv_path=Path.cwd() / ".env", override=False)


def add_address_arguments(parser, *, account=True, dot=True):
    if account:
        value = os.environ.get("DOTMAIL_ACCOUNT", "").strip()
        parser.add_argument("--account", default=value, required=not value)
    if dot:
        value = os.environ.get("DOTMAIL_DOT_ADDRESS", "").strip()
        parser.add_argument("--dot-address", default=value, required=not value)


def is_email(value):
    return bool(value and "@" in value and not any(c.isspace() for c in value))


def validate_addresses(parser, args, *, account=True):
    if account and not is_email(args.account):
        parser.error("Set DOTMAIL_ACCOUNT to the approved owner mailbox.")
    if not is_email(args.dot_address) or not args.dot_address.lower().endswith("@dotmail.com"):
        parser.error("Set DOTMAIL_DOT_ADDRESS to the exact approved Dotmail recipient.")

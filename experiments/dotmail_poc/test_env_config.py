import argparse
import os
import unittest
from unittest.mock import patch

from experiments.dotmail_poc.env_config import add_address_arguments, validate_addresses
from experiments.dotmail_poc import poc


class DotmailEnvironmentTests(unittest.TestCase):
    def test_environment_defaults_and_explicit_override(self):
        with patch.dict(os.environ, {
            "DOTMAIL_ACCOUNT": "owner@example.com",
            "DOTMAIL_DOT_ADDRESS": "fixture-agent@dotmail.com",
        }, clear=True):
            parser = argparse.ArgumentParser()
            add_address_arguments(parser)
            args = parser.parse_args([])
            validate_addresses(parser, args)
            self.assertEqual(args.account, "owner@example.com")
            self.assertEqual(args.dot_address, "fixture-agent@dotmail.com")
            args = parser.parse_args(["--account", "alternate@example.com"])
            self.assertEqual(args.account, "alternate@example.com")

    def test_no_address_is_not_a_default_recipient(self):
        with patch.dict(os.environ, {}, clear=True):
            parser = argparse.ArgumentParser()
            add_address_arguments(parser)
            with self.assertRaises(SystemExit):
                parser.parse_args([])

    def test_invalid_dotmail_domain_rejected(self):
        with patch.dict(os.environ, {
            "DOTMAIL_ACCOUNT": "owner@example.com",
            "DOTMAIL_DOT_ADDRESS": "wrong@example.com",
        }, clear=True):
            parser = argparse.ArgumentParser()
            add_address_arguments(parser)
            with self.assertRaises(SystemExit):
                validate_addresses(parser, parser.parse_args([]))

    def test_shared_mailbox_guard_is_configured_and_fail_closed(self):
        fields = {
            "DOTMAIL_TEST_SMTP_HOST": "smtp.example.com",
            "DOTMAIL_TEST_IMAP_HOST": "imap.example.com",
            "DOTMAIL_TEST_ADDRESS": "shared@example.com",
            "DOTMAIL_TEST_DOT_ADDRESS": "fixture-agent@dotmail.com",
            "DOTMAIL_TEST_PASSWORD": "not-real",
        }
        for env in (fields, {**fields, "DOTMAIL_SHARED_ADDRESS": "shared@example.com"}):
            with self.subTest(env=bool(env.get("DOTMAIL_SHARED_ADDRESS"))), \
                    patch.dict(os.environ, env, clear=True), \
                    patch("sys.argv", ["poc", "--send-one-test", "--adult-authorized-mailbox"]), \
                    patch.object(poc, "load_local_environment"), \
                    patch.object(poc.smtplib, "SMTP") as smtp:
                with self.assertRaises(SystemExit):
                    poc.main()
                smtp.assert_not_called()

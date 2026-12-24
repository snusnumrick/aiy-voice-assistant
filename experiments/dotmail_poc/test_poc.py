import email
import unittest
from email.message import EmailMessage
from unittest.mock import Mock
from experiments.dotmail_poc import poc


class ReplyTests(unittest.TestCase):
    def setUp(self):
        self.req = poc.make_request("owner-test@example.com", "fixture-agent@dotmail.com")

    def reply(self, sender="fixture-agent@dotmail.com", ref=None, subject=None):
        msg = EmailMessage()
        msg["From"] = sender
        msg["To"] = "owner-test@example.com"
        msg["Subject"] = subject or "Re: " + self.req["Subject"]
        msg["In-Reply-To"] = ref or self.req["Message-ID"]
        msg.set_content("Lisbon — " + self.req["Subject"].split()[-1] + "\n\n> quoted request")
        return msg.as_bytes()

    def test_match_exact_reply(self):
        valid = self.reply()
        response = poc.extract_reply(valid, self.req, "fixture-agent@dotmail.com")
        self.assertEqual(response, "Lisbon — " + self.req["Subject"].split()[-1])

    def test_reject_mismatches(self):
        self.assertIsNone(poc.extract_reply(self.reply(sender="evil@example.com"), self.req, "fixture-agent@dotmail.com"))
        self.assertIsNone(poc.extract_reply(self.reply(ref="<unrelated@example.com>"), self.req, "fixture-agent@dotmail.com"))
        self.assertIsNone(poc.extract_reply(self.reply(subject="Re: other"), self.req, "fixture-agent@dotmail.com"))

    def test_message_id_unique(self):
        other = poc.make_request("owner-test@example.com", "fixture-agent@dotmail.com")
        self.assertNotEqual(other["Message-ID"], self.req["Message-ID"])
        self.assertNotEqual(other["Subject"], self.req["Subject"])

    def test_imap_peek_matches_one_without_marking_read(self):
        imap = Mock()
        imap.uid.side_effect = [("OK", [b"42"]), ("OK", [(b"42 (BODY[]", self.reply())])]
        self.assertIn("Lisbon", poc.check_reply(imap, self.req, "fixture-agent@dotmail.com"))
        self.assertIn("BODY.PEEK[]", str(imap.uid.call_args_list))
        self.assertNotIn("STORE", str(imap.uid.call_args_list))

    def test_send_once_no_retry_on_ambiguous_failure(self):
        smtp = Mock()
        smtp.send_message.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            poc.send_once(smtp, self.req)
        smtp.send_message.assert_called_once()


class GogReplyTests(unittest.TestCase):
    def test_gmail_rewritten_id_used_only_after_matching_sent_message(self):
        from experiments.dotmail_poc import gog_probe
        req = poc.make_request("owner-test@example.com", "fixture-agent@dotmail.com")
        actual = EmailMessage()
        actual["From"] = req["From"]
        actual["To"] = req["To"]
        actual["Subject"] = req["Subject"]
        actual["Message-ID"] = "<gmail-rewritten@mail.gmail.com>"
        actual.set_content(req.get_content())
        reply = EmailMessage()
        reply["From"] = "fixture-agent@dotmail.com"
        reply["To"] = req["From"]
        reply["Subject"] = "Re: " + req["Subject"]
        reply["In-Reply-To"] = actual["Message-ID"]
        answer = "Lisbon — " + req["Subject"].split()[-1]
        reply.set_content(answer)
        from unittest.mock import patch
        with patch.object(gog_probe,"gog",return_value={"thread":{"messages":[
            {"id":"sent","labelIds":["SENT"]},{"id":"reply","labelIds":["INBOX"]}]}}), patch.object(
            gog_probe,"read_raw",side_effect=[actual.as_bytes(),reply.as_bytes()]):
            self.assertEqual(gog_probe.read_reply("owner-test@example.com","t",req,"fixture-agent@dotmail.com"),answer)

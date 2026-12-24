import tempfile, unittest
from pathlib import Path
from experiments.dotmail_poc.relay import Queue, authorize, RelayError

class RelayTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.q=Queue(Path(self.temp.name)/"queue.db")
        self.rid="1"*32
    def tearDown(self): self.temp.cleanup()
    def test_requires_exact_token(self):
        self.assertTrue(authorize("Bearer abc","abc"))
        self.assertFalse(authorize("Bearer abcd","abc"))
        self.assertFalse(authorize("abc","abc"))
    def test_submit_does_not_execute(self):
        r=self.q.submit(self.rid,"capital-portugal")
        self.assertEqual(r["status"],"pending")
        self.assertNotIn("answer",r)
        self.assertEqual(self.q.submit(self.rid,"capital-portugal"),r)
    def test_other_requests_denied(self):
        for request in ("send email to other person","cat ~/.config/gogcli","arbitrary instructions"):
            with self.assertRaises(RelayError):self.q.submit(self.rid,request)
    def test_queue_only_one_pending(self):
        self.q.submit(self.rid,"capital-portugal")
        with self.assertRaises(RelayError):self.q.submit("2"*32,"capital-portugal")
    def test_local_approval_and_no_duplicate(self):
        self.q.submit(self.rid,"capital-portugal")
        self.q.approve_demo(self.rid)
        r=self.q.get(self.rid)
        self.assertEqual(r["status"],"demo-complete")
        self.assertEqual(r["answer"],"Lisbon")
        with self.assertRaises(RelayError):self.q.approve_demo(self.rid)
    def test_unapproved_result_is_unavailable(self):
        self.q.submit(self.rid,"capital-portugal")
        self.assertEqual(self.q.get(self.rid),{"id":self.rid,"status":"pending"})
        with self.assertRaises(RelayError):self.q.get("2"*32)

    def test_real_claim_and_bounded_result(self):
        self.q.submit(self.rid,"capital-portugal")
        self.q.claim_real(self.rid)
        self.assertEqual(self.q.get(self.rid)["status"],"executing")
        with self.assertRaises(RelayError):self.q.claim_real(self.rid)
        with self.assertRaises(RelayError):self.q.finish_real(self.rid,"complete","arbitrary private data")
        self.q.finish_real(self.rid,"complete","Lisbon")
        self.assertEqual(self.q.get(self.rid)["answer"],"Lisbon")
        with self.assertRaises(RelayError):self.q.finish_real(self.rid,"complete","Lisbon")

class ApprovedDraftTests(unittest.TestCase):
    def test_draft_is_stable_and_only_fixed_question(self):
        from experiments.dotmail_poc.relay_worker import load_or_prepare_draft
        from email import policy
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "draft.eml"
            sender, recipient = "owner@example.com", "agent@dotmail.com"
            first = load_or_prepare_draft(path, sender, recipient)
            second = load_or_prepare_draft(path, sender, recipient)
            self.assertEqual(first.as_bytes(policy=policy.SMTP), second.as_bytes(policy=policy.SMTP))
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            first["Cc"] = "someone@example.com"
            path.write_bytes(first.as_bytes(policy=policy.SMTP))
            with self.assertRaises(ValueError):
                load_or_prepare_draft(path, sender, recipient)

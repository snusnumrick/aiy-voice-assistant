"""TLS-only local owner-approved delegation relay; no mail credentials or external calls."""
import argparse
import unicodedata
import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import ssl
import sys
import urllib.request
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


class RelayError(Exception):
    pass


GENERAL = "dotmail-task"
TEST = "capital-portugal"
MAX_TASK_BYTES = 2048
MAX_ANSWER_BYTES = 8192


def bounded_text(value, maximum):
    return (isinstance(value, str) and bool(value.strip())
            and len(value.encode("utf-8")) <= maximum
            and all(c in "\n\t" or (unicodedata.category(c) not in ("Cc","Cf","Cs")) for c in value))



def authorize(header, token):
    return bool(isinstance(header, str) and hmac.compare_digest(header.encode(), ("Bearer "+token).encode()))


class Queue:
    def __init__(self, db, allow_general=False):
        self.db = str(db)
        self.allow_general = allow_general
        with sqlite3.connect(self.db) as c:
            c.execute("BEGIN IMMEDIATE")
            c.execute("CREATE TABLE IF NOT EXISTS requests(id TEXT PRIMARY KEY, operation TEXT NOT NULL, status TEXT NOT NULL, answer TEXT, task TEXT)")
            if "task" not in {row[1] for row in c.execute("PRAGMA table_info(requests)")}:
                c.execute("ALTER TABLE requests ADD COLUMN task TEXT")

    @staticmethod
    def _validate_id(rid):
        if not isinstance(rid, str) or not re.fullmatch(r"[a-f0-9]{32}",rid):
            raise RelayError("invalid request ID")

    def submit(self, rid, operation, task=None):
        self._validate_id(rid)
        if operation == TEST and task is None:
            pass
        elif operation == GENERAL and self.allow_general and bounded_text(task, MAX_TASK_BYTES):
            pass
        else:
            raise RelayError("operation not enabled or invalid task")
        with sqlite3.connect(self.db) as c:
            c.execute("BEGIN IMMEDIATE")
            old=c.execute("SELECT operation,task FROM requests WHERE id=?",(rid,)).fetchone()
            if old:
                if tuple(old)!=(operation,task): raise RelayError("request ID conflict")
            else:
                if c.execute("SELECT 1 FROM requests WHERE status IN ('pending','executing')").fetchone():
                    raise RelayError("one request already pending")
                limit=1000 if self.allow_general else 10
                if c.execute("SELECT count(*) FROM requests").fetchone()[0]>=limit:
                    raise RelayError("queue limit")
                c.execute("INSERT INTO requests(id,operation,status,answer,task) VALUES(?,?,'pending',NULL,?)",(rid,operation,task))
        return self.get(rid)

    def get(self,rid):
        self._validate_id(rid)
        with sqlite3.connect(self.db) as c:
            row=c.execute("SELECT status,answer,operation FROM requests WHERE id=?",(rid,)).fetchone()
        if row is None: raise RelayError("unknown request")
        data={"id":rid,"status":row[0]}
        if row[1] is not None: data["answer"]=row[1]
        # Keep the original fixed public test wire format identical.
        if row[2] == GENERAL: data["operation"]=GENERAL
        return data

    def get_for_owner(self,rid):
        self._validate_id(rid)
        with sqlite3.connect(self.db) as c:
            row=c.execute("SELECT operation,task,status FROM requests WHERE id=?",(rid,)).fetchone()
        if row is None: raise RelayError("unknown request")
        return {"operation":row[0],"task":row[1],"status":row[2]}

    def approve_demo(self,rid):
        # This local-only approval does not send mail; it simulates worker result.
        with sqlite3.connect(self.db) as c:
            c.execute("BEGIN IMMEDIATE")
            changed=c.execute("UPDATE requests SET status='demo-complete',answer='Lisbon' WHERE id=? AND operation='capital-portugal' AND status='pending'",(rid,)).rowcount
            if changed!=1: raise RelayError("not pending")
        return self.get(rid)

    def reject_pending(self,rid):
        self._validate_id(rid)
        with sqlite3.connect(self.db) as c:
            c.execute("BEGIN IMMEDIATE")
            changed=c.execute("UPDATE requests SET status='withheld' WHERE id=? AND status='pending'",(rid,)).rowcount
            if changed!=1: raise RelayError("not pending")

    def claim_real(self,rid):
        self._validate_id(rid)
        with sqlite3.connect(self.db) as c:
            c.execute("BEGIN IMMEDIATE")
            operations=(TEST,GENERAL) if self.allow_general else (TEST,TEST)
            changed=c.execute("UPDATE requests SET status='executing' WHERE id=? AND operation IN (?,?) AND status='pending'",(rid,*operations)).rowcount
            if changed!=1: raise RelayError("not pending")

    def finish_real(self,rid,status,answer=None):
        self._validate_id(rid)
        if status not in ("complete","unknown","no-reply","withheld"):
            raise RelayError("invalid terminal status")
        with sqlite3.connect(self.db) as c:
            c.execute("BEGIN IMMEDIATE")
            row=c.execute("SELECT operation FROM requests WHERE id=? AND status='executing'",(rid,)).fetchone()
            if row is None: raise RelayError("not executing")
            if status=="complete":
                valid=(answer=="Lisbon" if row[0]==TEST else
                       self.allow_general and row[0]==GENERAL and bounded_text(answer,MAX_ANSWER_BYTES))
                if not valid: raise RelayError("unexpected answer")
            elif answer is not None: raise RelayError("unexpected answer")
            changed=c.execute("UPDATE requests SET status=?,answer=? WHERE id=? AND status='executing'",(status,answer,rid)).rowcount
            if changed!=1: raise RelayError("not executing")


def handler_for(queue,token,peer):
    class Handler(BaseHTTPRequestHandler):
        protocol_version="HTTP/1.0"
        def setup(self):
            self.request.settimeout(5)
            super().setup()
        def log_message(self,*args): pass
        def send_json(self,status,data):
            raw=json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(raw)))
            self.send_header("Cache-Control","no-store")
            self.end_headers()
            self.wfile.write(raw)
        def allowed(self):
            if self.client_address[0]!=peer or not authorize(self.headers.get("Authorization"),token):
                self.send_json(403,{"error":"forbidden"})
                return False
            return True
        def do_POST(self):
            if not self.allowed():return
            if self.path!="/v1/requests":
                self.send_json(404,{"error":"unknown route"});return
            try:
                length=int(self.headers.get("Content-Length","0"))
                if not 1<=length<=16384: raise RelayError("invalid length")
                data=json.loads(self.rfile.read(length))
                if not isinstance(data,dict) or set(data) not in ({"id","operation"},{"id","operation","task"}):
                    raise RelayError("unsupported fields")
                self.send_json(200,queue.submit(data["id"],data["operation"],data.get("task")))
            except (ValueError,RelayError,TypeError,UnicodeError):
                self.send_json(400,{"error":"invalid or unavailable request"})
        def do_GET(self):
            if not self.allowed():return
            m=re.fullmatch(r"/v1/requests/([a-f0-9]{32})",self.path)
            if not m:self.send_json(404,{"error":"unknown route"});return
            try:self.send_json(200,queue.get(m.group(1)))
            except RelayError:self.send_json(404,{"error":"unknown request"})
    return Handler


def serve(args):
    token=Path(args.token_file).read_text().strip()
    if len(token)<32:raise SystemExit("Token must contain at least 32 characters")
    q=Queue(args.db, allow_general=args.allow_general)
    server=HTTPServer((args.host,args.port),handler_for(q,token,args.peer))
    ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version=ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(args.cert,args.key)
    server.socket=ctx.wrap_socket(server.socket,server_side=True)
    print("Relay ready; owner review required; no mail credentials or external calls.",flush=True)
    server.serve_forever()


def client(args):
    url=urllib.parse.urlsplit(args.url)
    if url.scheme!="https" or not url.hostname or url.username or url.password or url.path not in ("","/") or url.query or url.fragment:
        raise SystemExit("Use exact https server origin")
    token=Path(args.token_file).read_text().strip()
    rid=args.id or secrets.token_hex(16)
    if not re.fullmatch(r"[a-f0-9]{32}",rid):raise SystemExit("invalid ID")
    data=None
    route="/v1/requests/"+rid
    if args.action=="submit":
        data=json.dumps({"id":rid,"operation":GENERAL,"task":args.task} if args.task is not None else {"id":rid,"operation":TEST}).encode()
        route="/v1/requests"
    request=urllib.request.Request(args.url.rstrip("/")+route,data=data,headers={"Authorization":"Bearer "+token,"Content-Type":"application/json"})
    # Trust only private demo CA/cert. No redirects to a different host; no proxy.
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self,*args,**kwargs):return None
    ctx=ssl.create_default_context(cafile=args.ca_file)
    ctx.minimum_version=ssl.TLSVersion.TLSv1_2
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),urllib.request.HTTPSHandler(context=ctx),NoRedirect())
    try:
        with opener.open(request,timeout=10) as r:
            out=json.loads(r.read(65536))
            print(json.dumps(out))
    except urllib.error.HTTPError as exc:
        print(json.dumps({"error":"rejected","status":exc.code}));sys.exit(1)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="cmd",required=True)
    s=sub.add_parser("serve")
    for k in ("host","peer","db","token-file","cert","key"):s.add_argument("--"+k,required=True)
    s.add_argument("--port",type=int,required=True)
    s.add_argument("--allow-general",action="store_true")
    c=sub.add_parser("client")
    for k in ("url","token-file","ca-file"):c.add_argument("--"+k,required=True)
    c.add_argument("action",choices=["submit","status"]);c.add_argument("--id");c.add_argument("--task")
    a=sub.add_parser("approve-demo")
    a.add_argument("--db",required=True);a.add_argument("--id",required=True)
    args=p.parse_args()
    if args.cmd=="serve":serve(args)
    elif args.cmd=="client":client(args)
    else: print(json.dumps(Queue(args.db).approve_demo(args.id)))


if __name__=="__main__":main()

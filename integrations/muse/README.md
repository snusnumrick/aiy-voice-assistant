# Optional Muse text integration

One optional transport inside the Cubie repository. It retains Cubie's normal app,
audio drivers, config, and Poetry environment unchanged. Muse is a separate
cloud agent: it takes task text, returns text, and can continue work in its own
chat. No Muse audio, file operations, or shell commands are registered.
This is for the eligible adult account owner only (not the child profile or an
unsupported region). The SDK token terms apply independently of the Apache-2.0
code license: https://gadgets.muse.ai/sdk-terms.

## Architecture

- Vendored, revision-pinned Apache-2.0 SDK Python modules handle authenticated
  VM lookup/wake, token rotation, Noise XX, WebSocket framing, chat submission,
  and reply event correlation. The stock Linux installer is **not** used.
- A restricted service subclass advertises an empty command list and rejects
  every device command (including a server-initiated shell or file request).
  No local socket server, systemd unit, listening microphone, or audio stack.
- One foreground task per invocation in a newly generated side conversation.
  An acknowledgement is distinct from completion. A missing reply, incomplete
  reply, or unknown send status is reported; the task is never resubmitted.
  Use the printed session ID to inspect the task in the Muse app. Results are
  printed locally; this experiment does not persist prompts or replies.
- The SDK may initiate a normal wake/reconnect before submission. Never treats
  an interrupted reply as permission to retry the task.
- Credential files are in a private, separate user-owned state directory,
  `~/.local/state/cubie-muse-poc/`. No credentials are in the repository.
  Normal operation refuses root and rejects an unsafe state-directory mode.
  The deployment account should also be OS-isolated from production credentials.

## Offline compatibility test on Cubie

Use the **existing Cubie Poetry Python** for its installed cryptography, but
install only the pinned, architecture-neutral WebSockets and Certifi wheels in
the prototype directory. These override imports for this process, not for Cubie. Do not
run the upstream installer, apt upgrades, or change Cubie's Python packages.

```sh
cd integrations/muse
PYTHON=/path/to/cubie/venv/bin/python bash bootstrap.sh
```

The script installs two SHA-256-pinned universal wheels, then uses `run.sh`
for each invocation. `run.sh` verifies the unmodified Mozilla CA bundle from
Certifi 2026.11.20 and sets OpenSSL’s CA file and a private empty hash-directory
only for the prototype subprocess. Hostname checks, CA-chain validation, and
the SDK’s compromised-root check remain enabled. It does not edit the system
CA store. It checks Python 3.9+, cryptography, WebSockets, OpenSSL/TLS trust,
and the availability of optional
BlueZ D-Bus Python bindings. It then performs four offline simulated task tests
including a real Noise XX handshake. `doctor` and `selftest` do not contact
Muse, open Bluetooth, record audio, or create any pairing.

If the existing cryptography import fails, do not attempt an unbounded ARM
source build or global update. Stop and consider a modern Linux relay.
If the trust store check fails, do not disable TLS checks; a supported trust
store is required. BlueZ/D-Bus is needed only for official initial phone pairing.
On a new trust-bundle release, review provenance, update both wheel and PEM
hashes, and rerun the SDK’s trust check before using the new bundle.

## Real-account test (explicit eligible adult owner, after offline test)

Obtain your own SDK token at https://gadgets.muse.ai while signed in. Do not
paste tokens into Slack or copy them into repository files. Read token terms
and use your own account. With a Bluetooth-capable Linux host and permissions
for the normal SDK pairing flow:

```sh
PYTHON="$PYTHON" ./run.sh pair --adult-account
# The token is prompted for privately; follow the app's developer-device pairing.
# If the D-Bus modules are missing, no pairing is attempted successfully.
# Do not bypass pairing or copy existing account credentials without explicit
# owner direction; the SDK documents separate pairing for headless devices.
printf 'Find the capital of Portugal and give its official tourism website.\n' > /tmp/muse-task.txt
PYTHON="$PYTHON" ./run.sh ask --adult-account --wait 120 --prompt-file /tmp/muse-task.txt
```

Do not submit a task again on an ambiguous result. Keep the original session ID
and inspect it in the app; a timeout does not cancel remote work. Confirmations
for account actions remain in Muse; do not try to circumvent them.
This first proof only tests research/task delegation. No local shell access,
email or purchasing tests.

## Test coverage and next gates

At revision 2321ad8, offline tests on macOS using Python 3.9.25, cryptography
43.0.3, WebSockets 15.0.1 passed: success, new side chat (initial 404), accepted
request with no response, and no acknowledgement. Every case proves a real
encrypted handshake, zero registered commands, denial of a server-requested
shell command, exactly one text submission, and bounded cleanup. The success
case includes an unrelated conversation event to verify reply isolation.

The actual ARMv6 Pi OS, TLS and Bluetooth dependencies still need verification.
A universal Python wheel was confirmed available, not a measured Pi runtime.
Once the device passes offline checks, pair using the user's phone and evaluate
one harmless task and one longer task. Measure setup, acknowledgment, completion,
and timeout behavior before considering Cubie integration.

### Buster Pi Zero W test and separate pairing

The actual Cubie is Raspbian 10, ARMv6, Python 3.9.20 and cryptography 46.0.0.
Four encrypted offline cases passed on it in 9.48 seconds. The 2020 system CA
store contains compromised emSign ECC Root CA - G3 and Comodo AAA Services
roots. Use the experiment’s pinned current CA bundle, not an exception or the
old production store. System Python 3.7 has D-Bus and GLib, but the Python 3.9
venv does not, and the host lacks native build headers for both libraries.
Do not attempt an upgrade on the running device just to pair it.

The SDK describes an official-compatible [one-time headless pairing workflow][pairing]
where a Bluetooth-capable machine pairs first, then the device identity,
SDK token and pairing JSON are moved together to the headless device. Use a
dedicated, owner-only directory and no running daemon on the pairing machine.
Our Ubuntu 24.04 host has Python 3.12, D-Bus, GLib, and a powered adapter with
peripheral/advertising capability. Read-only verification only; no pairing has
been attempted. If the adult account owner elects to pair there, use precisely
the restricted PoC, not the full unrestricted SDK; enter the SDK token via its
private terminal prompt, approve the new community device on the Muse phone
app, and only with explicit owner approval securely move the resulting state
files into the Pi’s separate 0700 state directory, preserving 0600 permissions.
Never run two live clients using the same identity. No credentials in Git,
Slack, a command-line argument, or ordinary logs.

[pairing]: https://github.com/meta/muse-gadget-sdk/blob/main/linux/docs/raspberry-pi-2-headless.md

### Live adult-account proof (2026-12-23)

The owner paired the restricted prototype on Ubuntu and explicitly authorized
moving the isolated credentials to Cubie for one harmless test. The Pi’s
`doctor` confirmed pairing present, certificate verification required, and
hostname validation enabled. One text prompt asking for Portugal’s capital
and official tourism website returned HTTP 200, a side-chat acknowledgement,
and the correct text reply: Lisbon and www.visitportugal.com. The elapsed
connection-and-answer time was 11.508 seconds (18.759 seconds including Python
startup and local trust initialization). No retry or device-side command was
needed; the production assistant remained active with its original PID.

The Ubuntu client remains inactive. Do not start it with the same identity.
This demonstrates a text-only task, not an unrestricted agent or a latency
benchmark for long-running actions. No production integration, child profile,
voice features, system packages or service settings were changed. Future use
must be limited to the eligible adult owner and supported regions; before
reusing or transferring this device, explicitly remove or revoke the test
credentials as appropriate.

## Optional feature in the shared Cubie application

Ordinary installations use the same code and Poetry lock: no additional packages,
background service, credential lookup or network requests when Muse is off.
To enable the tool on a **dedicated adult-only device in a supported region**,
first provision the two pinned wheels and pair the owner’s account as above.
Then set these keys in the device's untracked `user.json` (not the shared config):

```json
{
  "muse_enabled": true,
  "muse_eligible_adult_device": true,
  "muse_task_timeout_seconds": 3600,
  "muse_idle_timeout_seconds": 300
}
```

Never enable either flag on a shared/child device, and do not copy this local
configuration or the paired credentials when cloning Cubie for another person.
These flags attest a deployment choice; voice identity is not age verification.
Both flags default to false. Missing/invalid tokens, pairing or optional packages
leave the tool unregistered; it is also rechecked at call time. Removing either
flag and restarting Cubie restores ordinary mode with no Muse tool. Remove or
revoke credentials separately if the adult no longer needs them.

`src/muse_tool.py` exposes one `muse_task` to Cubie's ordinary text model and the
same Live tool registry. It starts only on a call, with a sanitized environment
and prompt on a private stdin pipe, keeping the pinned SDK's WebSockets 15 isolated from
Cubie's existing WebSockets 13. By default, a successful request keeps a
single text-only SDK process and authenticated connection alive for five
minutes of inactivity. Follow-up requests reuse that connection but always
get their own correlated conversation ID. A failed, partial, cancelled or
ambiguous request ends the worker without retrying; EOF/idle expiry closes
the connection, and a new explicit request starts a fresh worker. Set
`muse_idle_timeout_seconds` to 0 for one-shot behavior, or 1–3600 to
change the idle period. No extra process or connection starts at Cubie startup. The tool is for explicit adult public-research
or read-only planning requests; no private memory or files are automatically
forwarded. The transport never advertises local commands, and no task is
automatically resubmitted. Only one request may be in flight per process.
A local cancellation/timeout terminates the client, not remote work. Treat a
missing answer as uncertain and consult the Muse app before any new submission.

Set `muse_name` and optional `muse_name_aliases` in the device's `user.json`
to call the paired Muse by its personal name. For example, “Кубик, попроси
Степаниду …” delegates to Muse if that name and inflection are configured.
The Cubie address rule remains unchanged. Names do not cause startup network requests.

After pairing and enabling Muse on an eligible adult test device, run
`python -m src.muse_name_setup` once using Cubie's Python environment.
This asks the paired assistant for its own name and saves a validated label
and common Russian inflections in `user.json`; it never requests user details,
never runs on startup, and never retries an unclear response. The assistant
uses the saved name on its next start. You can change aliases locally.

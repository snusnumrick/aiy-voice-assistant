# Background jobs (experimental)

The worker is independent of conversation turns and reminders. Each slow tool's
background variant submits locally and returns a job ID immediately. When the
queue is enabled, the old synchronous variants of Wizard, Muse, lyrics and
music are not exposed to the conversational model; the implementations still
exist for devices with the queue disabled. The worker can run up to three jobs
concurrently (one per kind or shared provider group). The assistant can ask for status, list jobs, or stop local waiting.

- Enable with `async_jobs_enabled: true` in the device's private user.json.
  Default is off. Private state is stored in `async_jobs_file`, a SQLite database
  with mode 0600. Pending tool arguments are discarded on terminal transition.
- Wizard and lyrics use existing text tool processors. Muse uses the configured,
  eligible adult-only Muse integration and the user's configured personal name.
  No new Muse connection is enabled by the background flag. The Muse response
  wait defaults to 3600 seconds, independent of the regular queue timeout.
  A unique provider conversation ID is saved before dispatch and retained in
  the job record as provider_session_id, even after timeout or restart.
  The SDK subscription does not promise history replay, so an interrupted job
  remains unknown rather than automatically resending it.
- Nora and Muse implement the shared ExternalAssistantAdapter contract:
  submit once, read the existing status, and deliver the complete result as
  data only on their explicitly enabled adult device. Ordinary announcements
  use the configured conversational provider in a separate no-tools request:
  the full result and recent conversational context are treated as data, and
  Cubie conveys the useful answer naturally rather than reading URLs or the
  raw returned text. Ordinary dialogue and external replies use the same
  streaming sentence model, serial synthesis queue and ordered playback.
  Each phrase can play while the next one is being synthesized; a button
  press cancels any remaining generation and synthesis, without replaying an
  already-started automatic notice. Live receives the full data in its
  existing session.
  A status-only query leaves the automatic notice pending; the dedicated
  manual result read reserves it until speech is queued (normal mode) or
  drained (Live). If interrupted before delivery the claim is released.
  The saved answer remains available for deliberate rereading.
  Transport authentication and recovery remain provider-specific.
- New vocal songs are submitted as one job (`submit_song_job`): existing
  lyrics specialist, exact text handed to the configured music processor, one
  completion notice and a retrievable text/file result. Independent lyrics-only
  and music-only tools remain for explicit requests. Song/lyrics/music background
  jobs are mutually exclusive to avoid overlapping provider work.
- Song jobs use the existing configured music tool; a completed file is saved
  without playing or decoding it. Ask to play the saved song explicitly. No new
  provider or API key is configured by this feature.
- Nora's relay remains a restricted adult-device experiment, only the public
  Lisbon test. It requires separate `dotmail_jobs_enabled`,
  `dotmail_adult_device`, HTTPS origin `dotmail_relay_url`, private token-file
  path `dotmail_token_file`, and certificate path `dotmail_ca_file`.
  The relay worker still requires local owner approval. Never put Gmail
  credentials on Cubie or put the token itself in user.json.
- Both normal conversation and native Live use the same tool definitions and
  persistent worker. During GPT-Live, fixed completion notices use native
  `session.commentary.append` after a quiet pause, not a second TTS player.
  The matching acknowledgement records acceptance (not guaranteed heard).
  Gemini has a separately opt-in experimental realtime text event
  (`gemini_live_job_notices`, default off); no correlated acknowledgement
  exists, so it waits for a complete model turn. If no in-session notice
  is confirmed, ordinary button-idle mode announces it after Live exits.
  A new button press can interrupt a notice; the result remains available.
  Users can check job status in either Live provider regardless of notices.
- A remote dispatch is checkpointed before sending. After lost acknowledgement
  or restart, query the same request ID; never dispatch again automatically.
  For in-process provider calls with no resume API, restart leaves the status
  unknown rather than duplicating a potentially charged operation. Local
  cancellation cannot retract an already accepted external job.
- Background routing is the normal path for long work when enabled. Do not
  answer an explicitly delegated task independently or issue a second duplicate
  tool call. Existing pending Dot tasks report their state and ID instead of a
  generic queue-full message.

Test fixtures use mock processors and the restricted local relay. No paid music
generation, actual mail send or new Muse task is required for test coverage.

Native event contracts: https://developers.openai.com/api/docs/guides/live-delegation and https://ai.google.dev/api/live.

## Isolated verification, December 24, 2026

- Simulated the 35-second relay on the actual Pi Zero W (ARMv6, Python 3.9.20).
  Local submit 40.7 ms; completion 35.37 s; 322 concurrent 100 ms loop ticks;
  worst tick lateness 47.3 ms. Restarted the local worker after 5 seconds;
  the same remote request ID was polled, with exactly one simulated submission.
- Real local HTTPS adapter test used a temporary CA, a token and the existing
  restricted relay's owner-local demonstration approval. No email was sent.
- Native GPT-Live commentary wire format and correlated acknowledgement are
  tested with mock WebSocket events. Actual provider voice delivery remains
  an on-device integration test; the production service was not changed.

## Live smoke-test checklist (before enabling on device)

The test device's existing Gemini fallback is `gemini-live-1` with thinking
level `low` (read-only configuration check on December 24). Google's
[Live tool documentation](https://ai.google.dev/gemini-api/docs/live-api/tools#async-function-calling)
explicitly excludes function-response scheduling, including `WHEN_IDLE`, for
this model at LOW/MEDIUM/HIGH. Do not change the user's thinking level merely
to enable notices. Keep `gemini_live_job_notices` off by default; allow status
queries during Gemini Live and announce an unacknowledged result after exit.
The opt-in realtime text event is not equivalent to native idle scheduling.

Use one simulated 35-second job with a non-private fixed result, not an actual
email, provider generation, or remote assistant task. On GPT-Live verify:

1. The job returns its ID promptly; conversation continues while it runs.
2. Complete the job while the user is speaking. The notice waits for a real
   pause, is spoken once by the current Live voice, and overlaps neither the
   user nor the ongoing model response.
3. Reconnect after acknowledgement; the already announced job is not repeated.
4. Exit or force a provider fallback before completion. The same job ID remains
   retrievable; Gemini neither claims completion falsely nor interrupts the
   conversation. If no notice is confirmed, ordinary idle notification is due.

Capture actual audible behavior separately from WebSocket acceptance. Simulated
wire tests alone do not establish successful audio delivery or Gemini parity.

## Owner-computer relay (adult test device only)

The persistent local proof relay uses an enabled lingering user systemd service
on the owner computer, bound to its LAN address and allowing the test Cubie's IP and
a private bearer token over TLS. The process runs inside a bubblewrap mount
and PID namespace: no host home, Gmail profile, Hermes profile, or user
environment is mounted. Only the read-only relay code and private relay
queue/key directory are visible. No Gmail credentials leave the owner computer.

The fixed public-capital endpoint queues requests but never sends mail. A
separate local owner worker creates a stable private email draft and requires
explicit approval of the exact message before sending; it validates the
correlated response and returns only the expected public answer. The owner
worker is not reachable through the network service. To inspect or stop the
service, use `systemctl --user status cubie-dotmail-relay.service` or
`systemctl --user disable --now cubie-dotmail-relay.service` on the owner computer.
The HTTP result queue survives restart; a demo-complete result is simulated,
not evidence of email delivery. Broader personal-dot delegation is outside
this proof and needs separately scoped authorization. Never enable on child
devices or expose a public internet listener.


## Shared reminder notices and personal-dot tasks

Existing reminders keep their JSON schedule and recurrence. Each due occurrence
is written to the private delivery database before advancing the parent schedule.
Occurrence IDs are idempotent across interrupted writes and restarts. Due
reminders get priority over completed jobs, without consuming a background worker
slot. Ordinary idle delivery keeps the reminder bell, light and spoken text; GPT-Live
reads one exact short notice at a pause using native commentary. Timeline acceptance
alone does not mark delivered. Only a matching transcript and observed successful
local audio drain consume a native notice; an interruption or uncertain result
leaves it pending for ordinary delivery after the session. This is not proof that
a person heard it. Gemini in-session notices remain off unless explicitly enabled
and separately validated. The AIY button starts UNKNOWN until the first physical
edge, which is treated as idle when the recorder confirms no press.

General text delegation is opt-in per eligible adult device:
`dotmail_general_tasks_enabled`, `dotmail_agent_name`,
`dotmail_agent_aliases` alongside the existing adult/relay flags. The configured
personal Dot is exposed as `submit_dot_task_job`; no person's agent name is
hardcoded or required by the profile router. The relay's `--allow-general`
flag must be set on both network listener and owner worker. A request is queued
for the owner's review of its exact email; no automatic mail or instruction
execution. The correlated reply stays in owner-only staging until the owner
approves releasing its bounded plain text to Cubie. A child device can use
the same ordinary jobs/reminders code without these personal accounts.

### Trusted home-device automatic forwarding

Only after the adult owner explicitly enables hands-free forwarding,
`dotmail_trusted_home_auto` changes Cubie's acknowledgement; the setting does
not grant sending access by itself. A separate locally enabled owner-computer
worker (`cubie-dotmail-auto.service`) accepts general tasks from the existing
private relay queue, prepares a bounded fixed-address message and claims it
before sending. Gmail credentials remain in its independent owner profile,
never on Cubie or the sandboxed network listener. Automatic release requires
the same exact nonce/thread/address correlation plus Google's DKIM and DMARC
pass for the configured Dotmail domain. A durable receipt permits polling the
same sent thread after restart; missing delivery acknowledgement is terminal
unknown, never an automatic resend. No arbitrary recipients or commands.
Normal Dot confirmation rules still apply to actions beyond forwarding a
request and returning its answer to the authorized personal device. Disable
with `systemctl --user disable --now cubie-dotmail-auto.service` on the owner computer.
Do not enable this flag or worker for any child device.

The trusted-home automatic Dotmail worker waits up to 3600 seconds for a
correlated authenticated answer (configurable via --reply-timeout). The
deadline is persisted in its receipt; a restart never resends the message.

### Private owner addresses

On the trusted owner computer only, configure `DOTMAIL_ACCOUNT` (the
account already authorized to send) and `DOTMAIL_DOT_ADDRESS` (the exact
fixed recipient) in an ignored `.env` with permissions 0600. The owner
worker and manual probes accept these as defaults; explicit command-line
options still override for compatibility. A launcher running system Python
can export the dotenv file before invoking the worker. Do not put these
addresses in tracked configuration, a child profile, or the network relay
listener. The relay may know only its private queue and network capability.
See `.env.example`; only the owner computer's local environment contains real
values. The opt-in adult and trusted-home authorization flags remain in the
normal device config; credentials and addresses do not imply authorization.

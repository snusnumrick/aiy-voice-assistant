# Isolated Dotmail proof of concept

Dec 23 2026: A separate manual Gmail test with the owner's verified login
sent a short request to the configured personal Dotmail mailbox; a correlated reply
was received in the same Gmail thread in approximately 23 seconds.
Cubie's original mail server also passed a TLS-verified IMAPS login and
read-only INBOX selection on the Pi. No mailbox contents were retrieved.

This proof is deliberately not part of Cubie's main application. It needs
only Python standard-library SMTP/IMAP/TLS. Its default is dry-run; the
single actual request requires separate adult-only verified mailbox
credentials and a fresh explicit SEND confirmation. It accepts only a
harmless fixed geography answer with an unpredictable correlation token,
uses an exact In-Reply-To match, does not mark mail read, and never
automatically resends if delivery is uncertain. From/subject/thread checks
are correlation checks, not cryptographic sender authentication.

Do not verify the shared Cubie sender as an owner mailbox. A Dot-verified
mailbox can issue owner instructions: this is much broader than research.
Never provision it on a child's device. Prefer an adult-only authenticated
relay on a trusted server that keeps mailbox credentials off Cubie,
permits only constrained tasks, enforces a confirmation policy, limits
rate and concurrency, and returns data rather than raw email or instructions.
The relay is not implemented in this isolated transport probe.

Run offline:
    python -m unittest experiments.dotmail_poc.test_poc

Dry run:
    python -m experiments.dotmail_poc.poc

For a later authorized real test on a dedicated adult-only mailbox, set
DOTMAIL_TEST_SMTP_HOST, DOTMAIL_TEST_IMAP_HOST, DOTMAIL_TEST_ADDRESS,
DOTMAIL_TEST_PASSWORD, DOTMAIL_TEST_DOT_ADDRESS, DOTMAIL_SHARED_ADDRESS, and optional
DOTMAIL_TEST_SMTP_PORT. Use a fresh verified account distinct from the
existing shared Cubie sender (put its address in DOTMAIL_SHARED_ADDRESS; the probe refuses it). No credentials in git, logs, prompts, or chat.
The one-test CLI needs --send-one-test --adult-authorized-mailbox and then
interactive SEND confirmation. No ongoing deployment is authorized by this
probe. A production version must verify provider-authenticated reply
identity, not just From headers.

## GWS relay transport probe (for the always-on computer)

The GWS adapter uses the existing authenticated CLI without copying OAuth
credentials to Cubie. It is deliberately owner-operated, with a single
fixed harmless geography question and a fresh local SEND approval.
It does not open a listener or expose the CLI, filesystem or shell to Cubie.

    python -m experiments.dotmail_poc.gws_probe

Set DOTMAIL_DOT_ADDRESS in the owner computer’s ignored .env first. Dry-run only; validates Gmail API send shape without sending.
A real one-message test additionally requires --send and interactive
approval, on the already-authenticated owner computer only.

For any later remote interface, use a dedicated restricted credential
and an owner-controlled approval/allowlist, not remote shell access or
arbitrary Gmail API calls. Keep general Hermes and GWS credentials outside
the device. Do not expose free-form instructions to a privileged account
without the owner's explicit approval.

## Narrow relay demonstration

A temporary TLS listener on the owner computer was bound only to its LAN address,
accepted only the adult test Pi's IP and ephemeral bearer capability, and
exposed two routes: submission of one fixed public-fact request and status
of its random ID. Wrong token gave HTTP 403; the legitimate Pi request
remained pending until locally approved; then it retrieved the labeled
demo result. The listener was stopped and both temporary capabilities
removed. No account credentials entered the network-facing process.
The main Cubie service was unchanged.

The local relay_worker module separately supports one explicitly approved
fixed public request through the isolated gog profile; this remains a
proof, not a general-purpose mail or command proxy. Live mail transport
was independently proven using the 35-second round trip, including
Gmail canonical Message-ID rewriting. No third real email was sent.

## Private address configuration

On the owner computer, set DOTMAIL_ACCOUNT and DOTMAIL_DOT_ADDRESS in a private
.env (see the root .env.example). The CLI retains explicit --account and
--dot-address overrides for compatibility. Never set these on a child device,
in user.json, or on the network-facing sandbox. The systemd owner worker
can source the private environment file from its launcher (mode 0600).
If python-dotenv is not installed, source/export the file before invoking
these standard-library tools. The trusted-home flag and the specific
owner authorization are still required; configuring an address alone
does not grant permission to dispatch or release mail.

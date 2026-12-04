# Security Policy

## Supported versions

Only the latest commit on `main` (the version shown under the app title) is supported. Fixes land on `main`; there are no backported releases.

## Reporting a vulnerability

Please **do not open a public issue with exploit details**.

1. Use GitHub private vulnerability reporting: the repository's **Security** tab → **Report a vulnerability**.
2. If that option is not available, open a public issue that says only that you have a security report and asks for a private channel — leave out the details — and the maintainer will follow up.

Helpful to include: affected endpoint or file, impact, and minimal reproduction steps (no real tokens or third-party data). You can expect an acknowledgement within about 7 days; this is a personal project, so fix timelines are best-effort.

## Scope notes

- The app is a public, unauthenticated demo that spends metered Hugging Face and Modal resources; abuse and cost-exhaustion reports are in scope.
- Secrets (`HF_TOKEN`, Modal credentials) belong in Space/Modal secrets, never in the repo. If you find one committed, please report it privately.
- Vulnerabilities in the vendored VibeVoice model code (`third_party/vibevoice/`) or in the model weights should also be reported upstream to the original authors.

# Security policy

Do not report suspected vulnerabilities in public issues. Use GitHub's private
vulnerability reporting for `kwokchunghim/modal-vllm-concurrency`
when available, or contact the repository owner through a private channel listed on
their GitHub profile.

Include affected versions, impact, reproduction steps, and suggested mitigations. Do not
include real credentials, personal data, or production prompts in a report.

Before release, confirm:

- secrets and provider keys are stored outside the repository;
- logs and traces redact personal data, prompts, tokens, and credentials;
- data retention and deletion are documented;
- dependency and workflow updates have passed `make check-all`;
- backup, rollback, incident ownership, and security-reporting paths are tested.


Report suspected vulnerabilities privately.

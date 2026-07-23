# Security policy

Please do not report vulnerabilities with patient data, credentials, access
tokens, private dataset links, or hospital system details in a public issue.

Before sharing a checkpoint, verify that it contains only model metadata and
weights. Load PyTorch checkpoints only from trusted sources.

If a secret is committed, revoke or rotate it immediately, remove it from the
entire Git history, and publish a clean replacement history.

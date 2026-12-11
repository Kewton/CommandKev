# Security Policy

## Supported Versions

Only the latest release (the newest version on PyPI and GitHub Releases) is supported. Older releases are not maintained; upgrade before reporting an issue.

## Security Model Notes

- **Local-First & Unauthenticated by Default**: Both `kev serve` and `kev gui` bind to `127.0.0.1` by default and have no built-in authentication. Do not expose them directly to untrusted networks without a reverse proxy and authentication layer.
- **Safe Weight Serialization**: All pretrained presets use `safetensors` (no `pickle` deserialization) and are verified against pinned SHA-256 checksums before loading or moving into cache.
- **GUI Guardrails**: Mutating `/ui/api/*` endpoints enforce loopback `Host` / `Origin` checks (CSRF / DNS-rebinding protection) and confine all file access to the configured workspace directory.

## Reporting a Vulnerability

Please report suspected security vulnerabilities via [GitHub Security Advisories](https://github.com/Kewton/CommandKev/security/advisories/new) or open a private report rather than posting exploit details in a public issue.

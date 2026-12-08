"""Local management GUI for CommandKev (`kev gui`): datasets, models, training, inference.

Submodules:
- `registry`: filesystem-backed workspace registry (no FastAPI dependency)
- `jobs`: subprocess job runner for `kev` CLI chains (no FastAPI dependency)
- `service`: GUI actions -> registry updates + job chains
- `app`: FastAPI app (`/ui/api/*` + `/v1/kev/*`); requires the `server` extra
"""

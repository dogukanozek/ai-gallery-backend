# ai-gallery-backend

Django REST API + Celery + PostgreSQL (`pgvector`) + Redis backend for the AI Gallery Management Project.

## Architecture Rules
- Single-user local mode for initial phases (no auth/JWT until Phase 8).
- Pure JSON REST endpoints (no session/CSRF cookies required).
- Cursor-based pagination for all listing endpoints.
- Never perform AI inference or heavy image resizing inside Django views; enqueue Celery tasks and return `202 Accepted`.
- Keep AI providers abstracted behind interfaces in `apps/ai_pipeline/interfaces.py`.
- Keep all code, comments, and identifiers in English.

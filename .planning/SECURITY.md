# Security Audit — Sightline Web Deployment

**Verdict:** `SECURED`
**Threats Closed:** 6/6
**ASVS Level:** 2
**Open Threats:** 0

## Threat Verification

| Threat ID | Category | Severity | Disposition | Evidence |
|-----------|----------|----------|-------------|----------|
| T-01 | File upload & base64 hardening | high | mitigate | `app/security.py:42-50` (`_matches_allowed_magic_bytes` JPEG/PNG/WebP), `app/security.py:63-65` (`max_upload_bytes` 5 MB), `app/security.py:72-76` (PIL `img.format` allowlist), `app/security.py:78-86` (`max_image_dim` 4096 px pre-decode), `app/security.py:93-94` (`DecompressionBombError` → 413), `app/security.py:111-130` (strict `DATA_URL_PREFIX_RE`, `max_encoded_len`, `base64.b64decode(..., validate=True)`), `app/main.py:194-200` (bounded `file.read(max_bytes + 1)`), `app/main.py:188` & `app/schemas.py:42` (`min_face` bounded `24..512`). |
| T-02 | Rate limiting | high | mitigate | `app/security.py:135-189` (`SlidingWindowRateLimiter` with `threading.Lock()`, periodic `_prune_stale_locked` every 256 calls, bounded per-key deque), `app/main.py:46-48` (`_client_ip` uses `request.client.host`, does not trust spoofable `X-Forwarded-For`), `app/main.py:190` & `app/main.py:218` (enforced on both `/api/predict` and `/api/predict-frame`, returns HTTP 429 with `Retry-After`). |
| T-03 | HTTP security headers & CORS | high | mitigate | `app/security.py:24-35` (`CONTENT_SECURITY_POLICY` with `script-src 'self'`, `object-src 'none'`, `base-uri 'self'`, `frame-ancestors 'none'`), `app/security.py:192-208` (`SecurityHeadersMiddleware` sets `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, `Permissions-Policy: camera=(self), microphone=(), geolocation=()`, CSP), `app/main.py:112-126` (`allow_credentials=False` hardcoded; methods limited to `GET/POST/OPTIONS`, headers to `Content-Type/Accept`), `app/config.py:20-23` (localhost-only defaults). |
| T-04 | Frontend XSS hygiene | high | mitigate | `web/index.html`, `web/app.js`, `web/icons.js`: zero `innerHTML`, `outerHTML`, `insertAdjacentHTML`, `document.write`, `eval`, `new Function`, or `javascript:` sinks. No inline `<script>` blocks (`web/index.html` loads module `app.js`). No inline `on*=` event handlers. Dynamic DOM updates use `createElement`, `textContent`, `replaceChildren`, and `createElementNS`. |
| T-05 | Container & CI/CD hardening | medium | mitigate | `Dockerfile` (multi-stage `python:3.12-slim`, `--no-install-recommends`, non-root `appuser` UID/GID 10001, `HEALTHCHECK`). `.dockerignore` excludes `.git/`, `.github/`, `.venv/`, `data/`, `experiments/`, `reports/`, `tests/`, `.planning/`, `docs/`, `*.pth/*.pt/*.ckpt`, `.env*`. `docker-compose.yml` (`mem_limit: 1g`, `read_only: true`, `tmpfs: [/tmp]`, `no-new-privileges:true`). `.github/workflows/ci.yml` uses official actions, `push: false`, no secrets leaked. |
| T-06 | Error handling (no stack trace leakage) | medium | mitigate | `app/main.py:128-134` (global `Exception` handler logs traceback server-side via `logger.exception` and returns generic `{"detail": "Internal server error."}` with HTTP 500). Startup failures degrade cleanly to 503. Validation/size errors return controlled 400/413 responses. |

## Non-Blocking Defense-in-Depth Recommendations

1. Add a `max_length` constraint on `FrameRequest.image` in `app/schemas.py`.
2. Add an optional `max_keys` hard cap on `SlidingWindowRateLimiter` in `app/security.py`.
3. Pin `FER_ALLOWED_ORIGINS` to the deployed origin in `render.yaml` instead of `"*"`.
4. Add `cap_drop: [ALL]` in `docker-compose.yml`.
5. Declare explicit `permissions: contents: read` in `.github/workflows/ci.yml` and consider SHA pinning actions.
6. Enable `Strict-Transport-Security` at the reverse proxy edge in production.

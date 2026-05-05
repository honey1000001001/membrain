# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 1.0.x   | :white_check_mark: |
| < 1.0   | :x:                |

## Reporting a Vulnerability

If you discover a security vulnerability in MemBrain, please report it responsibly.

**Do NOT open a public GitHub issue for security vulnerabilities.**

### How to Report

1. **Email:** Send details to the project maintainer (see README.md for contact)
2. **Subject:** `[SECURITY] MemBrain Vulnerability Report`
3. **Include:**
   - Description of the vulnerability
   - Steps to reproduce
   - Potential impact
   - Suggested fix (if any)

### What to Expect

- **Acknowledgment** within 48 hours
- **Status update** within 7 days with assessment
- **Fix timeline** depends on severity:
  - Critical: within 7 days
  - High: within 14 days
  - Medium/Low: next minor release

## Security Features

MemBrain includes several security mechanisms:

### Data Encryption

- **Algorithm:** AES-256-GCM
- **Key hierarchy:** Master Key → User Key
- **Encrypted fields:** `content_text`, `content_media` files, `summary`
- **Not encrypted (needed for retrieval):** embeddings, cues, emotion, metadata

### Authentication

- **API key authentication** via `Authorization: Bearer <key>` header
- Configured via `MEMBRAIN_API_KEY` environment variable
- When empty, authentication is disabled (development mode only)

### Privacy

- **Permanent deletion:** `DELETE /api/v1/memories/{id}/forget` removes data from all backends
- **Batch deletion:** Criteria-based forgetting for GDPR compliance
- **Data export:** `GET /api/v1/memories/export/{user_id}` for data portability
- **Audit logging:** All deletion operations are logged

### Recommendations for Production

- Set a strong `MEMBRAIN_MASTER_KEY` (32+ random bytes)
- Enable API key authentication (`MEMBRAIN_API_KEY`)
- Use TLS termination via a reverse proxy
- Restrict database ports to internal network
- Use unique, strong passwords for all database services
- Set `MEMBRAIN_ENV=production` for JSON log output
- Restrict CORS origins (replace `["*"]` in `main.py`)
- Run regular security audits of access logs

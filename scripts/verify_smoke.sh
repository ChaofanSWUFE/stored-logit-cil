#!/usr/bin/env bash
set -euo pipefail

# Run unit tests and synthetic end-to-end smoke tests (CPU only, no external downloads).
pytest tests/ -v

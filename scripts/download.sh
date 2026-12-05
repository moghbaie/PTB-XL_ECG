#!/usr/bin/env bash
# Download PTB-XL v1.0.3 (100 Hz signals only) and PTB-XL+ v1.0.1 from PhysioNet's open S3 bucket.
# No AWS account needed. Re-running is safe: aws s3 sync only fetches missing/changed files.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
aws s3 sync --no-sign-request --only-show-errors --exclude "records500/*" \
  s3://physionet-open/ptb-xl/1.0.3/ "$ROOT/data/ptb-xl/"
aws s3 sync --no-sign-request --only-show-errors \
  s3://physionet-open/ptb-xl-plus/1.0.1/ "$ROOT/data/ptb-xl-plus/"
echo "DOWNLOAD_DONE"

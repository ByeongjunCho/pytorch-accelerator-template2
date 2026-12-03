#!/usr/bin/env bash
set -euo pipefail
accelerate launch -m src.train "$@"

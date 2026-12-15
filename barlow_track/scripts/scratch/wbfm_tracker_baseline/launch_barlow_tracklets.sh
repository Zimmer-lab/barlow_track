#!/usr/bin/env bash
# Compatibility entry point for the original Barlow-only command.
set -euo pipefail
exec bash "$(dirname "$0")/launch_tracklets.sh" --barlow "$@"

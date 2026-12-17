#!/bin/sh
# Starts Granulo and opens it in the browser. Press Ctrl+C to stop it.
cd "$(dirname "$0")" || exit 1
if ! command -v uv >/dev/null 2>&1; then
  echo "Granulo needs uv, which installs Python and the packages for you. Install it from"
  echo "https://docs.astral.sh/uv/getting-started/installation/ then run this script again."
  exit 1
fi
echo "Starting Granulo. The first start installs Python and the packages: it takes a few minutes."
exec uv run granulo serve --open

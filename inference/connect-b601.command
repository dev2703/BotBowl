#!/bin/zsh
set -eu
exec uv run --python 3.12 --script "${0:A:h}/check_contact.py" "$@"

#!/bin/zsh
set -eu
exec uv run --python 3.12 --script "${0:A:h}/start_buttons.py" --deployment clove-robotics/b601-button-pi05-contact-v1 --continuous "$@"

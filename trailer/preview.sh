#!/usr/bin/env bash
# Contact sheet of one camera move (see film.gd): preview.sh <rally.bin> <move> <from> <to>
# -> preview/<move>.png, one picture per second of the rally
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="${PROJECT:-$HERE/../../pelota}"
GODOT="${GODOT:-godot}"
mkdir -p "$HERE/preview" "$HERE/user"
XDG_DATA_HOME="$HERE/user" "$GODOT" --path "$PROJECT" --windowed --resolution 1280x720 \
	--fixed-fps 60 -s "$HERE/film.gd" -- "$1" "$2" "$3" "$4" preview "$HERE/preview" 2>&1 \
	| grep -E "SCRIPT ERROR|Parse Error" || true
ls "$HERE/preview/$2.png"

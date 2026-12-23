#!/usr/bin/env bash
# Films a rally (see film.gd) with several camera moves, one video each:
#   film.sh <rally.bin> <move>:<from>:<to> ...  ->  raw/<rally>_<move>_<from>.avi
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="${PROJECT:-$HERE/../../pelota}"
GODOT="${GODOT:-godot}"
RALLY="$1"; shift
NAME="$(basename "$RALLY" .bin)"
mkdir -p "$HERE/raw" "$HERE/user"

cat > "$PROJECT/override.cfg" <<CFG
[editor]
movie_writer/mjpeg_quality=0.92
movie_writer/disable_vsync=true

[display]
window/size/window_width_override=1600
window/size/window_height_override=900
window/size/fullscreen=false
CFG
trap 'rm -f "$PROJECT/override.cfg"' EXIT

for take in "$@"; do
	IFS=: read -r move from to <<< "$take"
	echo "Filming $NAME $move $from-$to"
	XDG_DATA_HOME="$HERE/user" "$GODOT" --path "$PROJECT" --windowed --resolution 1600x900 \
		--write-movie "$HERE/raw/${NAME}_${move}_$from.avi" --fixed-fps 60 \
		-s "$HERE/film.gd" -- "$RALLY" "$move" "$from" "$to" 2>&1 | grep -E "SCRIPT ERROR" || true
	ls -lh "$HERE/raw/${NAME}_${move}_$from.avi"
done

#!/usr/bin/env bash
# Records shots of the trailer (see capture.gd): tools/record.sh <shot>... into raw/<shot>.avi
# Runs the game from an own user folder, so the saved settings of the game stay as they are.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="${PROJECT:-$HERE/../../pelota}"
GODOT="${GODOT:-godot}"
mkdir -p "$HERE/raw" "$HERE/user"

# Movie Maker settings of the project: a better video quality than the default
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

for shot in "$@"; do
	echo "Recording $shot"
	XDG_DATA_HOME="$HERE/user" "$GODOT" --path "$PROJECT" --windowed --resolution 1600x900 \
		--write-movie "$HERE/raw/$shot.avi" --fixed-fps 60 \
		-s "$HERE/capture.gd" -- "$shot" "$HERE/raw/$shot.log" 2>&1 | grep -E "SCRIPT ERROR" || true
	ls -lh "$HERE/raw/$shot.avi"
done

## Finds long rallies for the trailer. Plays an AI match without video (fast, headless) and saves
## the longest rally of it, with the replay frames of the match (see MatchReplayController), to a
## file that film.gd plays back with the camera it likes:
##
##   godot --headless --fixed-fps 60 --path pelota -s scout.gd -- <player> <opponent> <seconds> <out>
##
## The file holds a Dictionary: players (names), hits (shots of the rally), duration, frames
## (replay frames, times from 0 at the first frame of the slice), hit_events ([time, player
## index, ...] of every stroke in the slice) and rally_start / rally_end (the rally's times).
extends SceneTree

const PLAYERS_DIR := "res://scenes/player/resources/data/"
## Seconds of the point before the rally (the serve), and after its end, that are kept
const LEAD_IN: float = 6.0
const LEAD_OUT: float = 3.5
const STATE_IDLE: int = 1
const STATE_PLAY: int = 4

var _replay
var _hits: Array = []
var _rallies: Array = []


func _initialize() -> void:
	_run.call_deferred()


func _run() -> void:
	var args: PackedStringArray = OS.get_cmdline_user_args()
	var names: Array = [args[0], args[1]]
	var seconds: float = float(args[2])
	seed(int(Time.get_ticks_usec()))
	root.get_node("GlobalGameData").set_match_players(
		load(PLAYERS_DIR + names[0] + ".tres"), load(PLAYERS_DIR + names[1] + ".tres")
	)
	change_scene_to_file("res://scenes/match/tennis_match.tscn")
	await process_frame
	await process_frame
	var match_manager = current_scene.match_manager
	_replay = current_scene.get_node("MatchReplay")
	for i in 2:
		var player = [match_manager.player0, match_manager.player1][i]
		player.ball_hit.connect(func() -> void: _hits.append([_replay._elapsed_seconds, i]))

	var state: int = -1
	var rally_start: float = 0.0
	var hits_before: int = 0
	var serve_start: float = 0.0
	var elapsed: float = 0.0
	while elapsed < seconds:
		await physics_frame
		elapsed += 1.0 / 60.0
		var now: int = match_manager.current_state
		if now == state:
			continue
		if now == STATE_PLAY:
			rally_start = _replay._elapsed_seconds
			hits_before = _hits.size()
		elif state == STATE_PLAY:
			_rallies.append({
				"hits": _hits.size() - hits_before,
				"start": rally_start,
				"end": _replay._elapsed_seconds,
				"serve": serve_start,
			})
		elif state == STATE_IDLE and now != STATE_PLAY:
			serve_start = _replay._elapsed_seconds
		state = now

	_rallies.sort_custom(func(a, b) -> bool: return a["hits"] > b["hits"])
	var best: Dictionary = _rallies[0]
	var lengths: Array = _rallies.slice(0, 5).map(func(r) -> int: return r["hits"])
	print("SCOUT %s vs %s: %d rallies, longest %s" % [names[0], names[1], _rallies.size(), lengths])
	_save(args[3], names, best)
	quit()


func _save(path: String, names: Array, rally: Dictionary) -> void:
	var from: float = maxf(rally["serve"] - 1.0, 0.0)
	var to: float = rally["end"] + LEAD_OUT
	var frames: Array = []
	for frame: Dictionary in _replay._frames:
		if frame["time"] >= from and frame["time"] <= to:
			var copy: Dictionary = frame.duplicate()
			copy["time"] = frame["time"] - from
			frames.append(copy)
	var hit_events: Array = []
	for hit: Array in _hits:
		if hit[0] >= from and hit[0] <= to:
			hit_events.append([hit[0] - from, hit[1]])
	var data := {
		"players": names,
		"hits": rally["hits"],
		"duration": to - from,
		"rally_start": rally["start"] - from,
		"rally_end": rally["end"] - from,
		"frames": frames,
		"hit_events": hit_events,
	}
	var file := FileAccess.open(path, FileAccess.WRITE)
	file.store_var(data)
	file.close()
	print(
		"SCOUT saved %s: %d shots, %.1f s, %d frames" % [path, rally["hits"], to - from, frames.size()]
	)

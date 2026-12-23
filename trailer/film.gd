## Films a rally saved by scout.gd with one scripted camera move. Plays the rally back with the
## match's replay (see MatchReplayController), plays the strokes and the crowd's cheer, and moves a
## camera of its own by the rules of the chosen move:
##
##   godot --path pelota --write-movie raw/x.avi --fixed-fps 60 --resolution 1600x900 \
##       -s film.gd -- <rally.bin> <move> <from s> <to s> [preview <png folder>]
##
## With "preview" it takes one picture a second instead and writes a contact sheet (no video).
## Moves: chase, side, orbit, overhead, crane, net, low, ballpov, tv, wide, split (the split screen of
## two players, no camera of its own).
extends SceneTree

const PLAYERS_DIR := "res://scenes/player/resources/data/"
## 3D resolution relative to the video: supersampling, which only costs recording time
const SUPERSAMPLING: float = 1.5
const ULTRA_PRESET: int = 3
## Keeps the camera in the airspace over the court: clear of the stands and the umpire chair
const LIMIT := Vector3(8.8, 40.0, 34.0)

var _data: Dictionary
var _move: String
var _from: float
var _to: float
var _preview_dir: String = ""
var _preview_shots: Array[Image] = []
var _next_shot: float = 0.0

var _match
var _replay
var _players: Array = []
var _crowd
var _cam: Camera3D
var _attributes: CameraAttributesPractical

var _next_hit: int = 0
var _cheered: bool = false
var _ready_to_film: bool = false

## Smoothed state of the camera and what it follows
var _cam_pos := Vector3(0.0, 8.0, 20.0)
var _look := Vector3(0.0, 1.0, 0.0)
var _ball := Vector3(0.0, 1.0, 12.0)
var _ball_dir := Vector3(0.0, 0.0, -1.0)
var _last_ball := Vector3(0.0, 1.0, 12.0)


func _initialize() -> void:
	_run.call_deferred()


func _run() -> void:
	var args: PackedStringArray = OS.get_cmdline_user_args()
	var file := FileAccess.open(args[0], FileAccess.READ)
	_data = file.get_var()
	_move = args[1]
	_from = float(args[2])
	_to = minf(float(args[3]), _data["duration"] - 0.05)
	if args.size() > 5 and args[4] == "preview":
		_preview_dir = args[5]

	root.get_node("GraphicsSettings").select_preset(ULTRA_PRESET)
	root.scaling_3d_mode = Viewport.SCALING_3D_MODE_BILINEAR
	root.scaling_3d_scale = SUPERSAMPLING if _preview_dir.is_empty() else 1.0
	root.get_node("GlobalGameData").set_match_players(
		load(PLAYERS_DIR + _data["players"][0] + ".tres"),
		load(PLAYERS_DIR + _data["players"][1] + ".tres")
	)
	change_scene_to_file("res://scenes/match/tennis_match.tscn")
	await process_frame
	await process_frame
	_setup()
	_ready_to_film = true


func _setup() -> void:
	_match = current_scene.match_manager
	_players = [_match.player0, _match.player1]
	_replay = current_scene.get_node("MatchReplay")
	_crowd = current_scene.get_node("Crowd")
	_replay._frames.assign(_data["frames"])
	_replay._elapsed_seconds = _data["duration"]
	_replay._is_recording = false
	_replay.start_playback()
	_replay._seek_to_time(_from)
	_next_shot = _from
	# Only the picture of the court: no score panel, status panels, replay controls or menus
	for child in current_scene.get_children():
		if child is CanvasLayer or child is Control:
			child.visible = false
	if _move == "split":
		# Split screen of two players, each half following its player (see SplitscreenManager)
		var splitscreen = current_scene.splitscreen
		splitscreen.process_mode = Node.PROCESS_MODE_ALWAYS
		splitscreen.visible = true
		splitscreen._set_mode(1)
	# The crowd and the umpire go on while the replay has the tree paused
	for node in [_crowd, _match.umpire]:
		node.process_mode = Node.PROCESS_MODE_ALWAYS
		node.follow_ball(_replay._replay_ball)
	while _next_hit < _data["hit_events"].size() and _data["hit_events"][_next_hit][0] < _from:
		_next_hit += 1

	_attributes = CameraAttributesPractical.new()
	_attributes.dof_blur_far_enabled = true
	_attributes.dof_blur_amount = 0.07
	_cam = Camera3D.new()
	_cam.attributes = _attributes
	_cam.near = 0.05
	_cam.far = 400.0
	current_scene.add_child(_cam)
	_cam.make_current()
	_snap_to_start()


func _process(delta: float) -> bool:
	if not _ready_to_film:
		return false
	var playhead: float = _replay._playhead_seconds
	_track_ball(delta)
	_play_sounds(playhead)
	_move_camera(playhead, delta)
	if not _preview_dir.is_empty() and playhead >= _next_shot:
		_next_shot += 1.0
		_preview_shots.append(root.get_texture().get_image())
	if playhead >= _to:
		if not _preview_dir.is_empty():
			_save_sheet()
		return true
	return false


## Where the ball is and which way it flies, smoothed.
func _track_ball(delta: float) -> void:
	var replay_ball: Node3D = _replay._replay_ball
	if replay_ball.visible:
		_ball = replay_ball.global_position
		var velocity: Vector3 = _ball - _last_ball
		velocity.y = 0.0
		if velocity.length() > 0.02:
			_ball_dir = _ball_dir.lerp(velocity.normalized(), 1.0 - exp(-8.0 * delta)).normalized()
		_last_ball = _ball


func _play_sounds(playhead: float) -> void:
	var hits: Array = _data["hit_events"]
	while _next_hit < hits.size() and hits[_next_hit][0] <= playhead:
		var player = _players[hits[_next_hit][1]]
		player.audio_stream_player.stream = player.stroke_sounds_flat.pick_random()
		player.audio_stream_player.play()
		_next_hit += 1
	if not _cheered and playhead >= _data["rally_end"] + 0.3:
		_cheered = true
		_crowd.cheer(1.0)


func _snap_to_start() -> void:
	_track_ball(0.0)
	_move_camera(_from, 1000.0)


func _ease(x: float) -> float:
	x = clampf(x, 0.0, 1.0)
	return x * x * (3.0 - 2.0 * x)


## Where the cursor of the move puts the camera at `t`, then follows with the given smoothing.
func _move_camera(t: float, delta: float) -> void:
	var local: float = t - _from
	var pos: Vector3
	var look: Vector3
	var pos_tau: float = 0.25
	var look_tau: float = 0.1
	var fov: float = 55.0
	match _move:
		"chase":
			# Flies behind the ball, low, whipping around it at every stroke
			pos = _ball - _ball_dir * 2.8 + Vector3(0.0, 0.55, 0.0)
			look = _ball + _ball_dir * 3.0
			pos_tau = 0.2
			look_tau = 0.1
			fov = 72.0
		"side":
			# Slides along the sideline at the height of the net, following the ball with a long lens
			var z: float = clampf(_ball.z * 0.9, -13.0, 13.0)
			pos = Vector3(7.6, 1.0 + 0.25 * sin(t * 0.6), z)
			look = (_ball + _players[_next_hitter()].global_position + Vector3(0.0, 1.0, 0.0)) * 0.5
			pos_tau = 0.4
			look_tau = 0.15
			fov = 30.0
		"orbit":
			# Circles the player who is about to hit
			var next_player = _players[_next_hitter()]
			var target: Vector3 = next_player.global_position + Vector3(0.0, 1.2, 0.0)
			var angle: float = 0.55 * local + (0.6 if _next_hitter() == 0 else 3.4)
			pos = target + Vector3(cos(angle) * 4.0, 0.3 + 0.5 * sin(0.8 * local), sin(angle) * 4.0)
			look = target
			pos_tau = 0.3
			look_tau = 0.2
			fov = 50.0
		"overhead":
			pos = Vector3(_ball.x * 0.3, 17.0, _ball.z * 0.5 + 0.01)
			look = Vector3(_ball.x * 0.3, 0.0, _ball.z * 0.5)
			pos_tau = 0.5
			look_tau = 0.5
			fov = 58.0
		"crane":
			# Down from above the stands to behind the server, then onto the ball
			var x: float = clampf(local / 7.5, 0.0, 1.0)
			var k: float = 1.0 - (1.0 - x) * (1.0 - x)
			pos = Vector3(6.0, 16.0, 24.0).lerp(Vector3(1.8, 1.7, 15.5), k)
			var server = _players[_first_hitter()]
			look = server.global_position + Vector3(0.0, 1.4, 0.0)
			if _replay._replay_ball.visible and local > 5.0:
				look = look.lerp(_ball, _ease((local - 5.0) / 2.0))
			pos_tau = 0.3
			look_tau = 0.15
			fov = lerpf(60.0, 42.0, k)
		"net":
			# Over the net tape, turning its head with the ball
			pos = Vector3(1.4, 1.45, 0.5)
			look = _ball
			pos_tau = 5.0
			look_tau = 0.08
			fov = 55.0
		"low":
			# On the ground in front of the player who hits next, looking up at them as the ball
			# arrives
			var hitter = _players[_next_hitter()]
			var from_net: float = signf(hitter.global_position.z)
			# Never nearer to the net than 3.5 m, whatever the player does
			var z: float = from_net * maxf(absf(hitter.global_position.z - from_net * 6.5), 3.5)
			pos = Vector3(hitter.global_position.x * 0.6, 0.28, z)
			look = hitter.global_position.lerp(_ball, 0.25) + Vector3(0.0, 1.2, 0.0)
			look.y = clampf(look.y, 0.9, 1.6)
			pos_tau = 0.5
			look_tau = 0.18
			fov = 45.0
		"ballpov":
			# Rides the ball
			pos = _ball + _ball_dir * 0.2
			look = _ball + _ball_dir * 12.0 + Vector3(0.0, -0.5, 0.0)
			pos_tau = 0.04
			look_tau = 0.12
			fov = 95.0
		"tv":
			# Like the game's broadcast camera behind the baseline: a long lens panning with the ball
			pos = Vector3(0.0, 9.9, 32.2)
			look = Vector3(_ball.x * 0.5, 0.8, _ball.z * 0.6)
			pos_tau = 1.0
			look_tau = 0.45
			fov = 29.0
		"split", "wide":
			pos = Vector3(-6.0, 7.0, 20.0)
			look = Vector3(0.0, 1.0, 0.0)
			pos_tau = 1.0
			look_tau = 1.0
			fov = 50.0
	pos = pos.clamp(-LIMIT, LIMIT)
	var pos_k: float = 1.0 - exp(-delta / pos_tau)
	var look_k: float = 1.0 - exp(-delta / look_tau)
	_cam_pos = _cam_pos.lerp(pos, pos_k)
	_look = _look.lerp(look, look_k)
	var up := Vector3.UP
	if _move == "overhead":
		up = Vector3(sin(0.05 * local), 0.0, -cos(0.05 * local))
	_cam.look_at_from_position(_cam_pos, _look, up)
	_cam.fov = fov
	var distance: float = _cam_pos.distance_to(_look)
	_attributes.dof_blur_far_distance = maxf(distance * 1.6, 7.0)
	_attributes.dof_blur_far_transition = maxf(distance * 1.2, 6.0)


## Index of the player who hits the ball next: the one who did not hit it last.
func _next_hitter() -> int:
	var hits: Array = _data["hit_events"]
	var last: int = _next_hit - 1
	if last < 0:
		return hits[0][1] if not hits.is_empty() else 0
	return 1 - int(hits[last][1])


func _first_hitter() -> int:
	return int(_data["hit_events"][0][1])


func _save_sheet() -> void:
	var columns: int = 4
	var size := Vector2i(400, 225)
	var rows: int = ceili(_preview_shots.size() / float(columns))
	var sheet := Image.create(columns * size.x, rows * size.y, false, Image.FORMAT_RGBA8)
	for i in _preview_shots.size():
		var shot: Image = _preview_shots[i]
		shot.convert(Image.FORMAT_RGBA8)
		shot.resize(size.x, size.y, Image.INTERPOLATE_BILINEAR)
		sheet.blit_rect(
			shot, Rect2i(Vector2i.ZERO, size), Vector2i((i % columns) * size.x, (i / columns) * size.y)
		)
	sheet.save_png("%s/%s.png" % [_preview_dir, _move])

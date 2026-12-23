## Records one shot of the trailer with Godot's Movie Maker (see record.sh, which runs it):
##
##   godot --path pelota --write-movie raw/<shot>.avi --fixed-fps 60 --resolution 1600x900 \
##       -s capture.gd -- <shot> raw/<shot>.log
##
## A shot is the main menu or a match between two AI players seen from one camera view. The
## match is recorded for a fixed time; every serve, rally and point is logged next to the video
## (<video>.log: video time in seconds, event, shots of the rally) so the best rallies can be cut
## out afterwards without watching the footage.
extends SceneTree

const PLAYERS_DIR := "res://scenes/player/resources/data/"
## Camera views by name, as in UiSettings.CameraView (an autoload is not known to a script run
## with -s while it compiles)
const VIEWS := {"broadcast": 0, "elevated": 1, "courtside": 2, "overhead": 3, "player": 4}
const ULTRA_PRESET: int = 3
## States of MatchManager.MatchState (its class cannot be named here, see above)
const STATE_NAMES := ["NOT_STARTED", "IDLE", "SERVE", "SECOND_SERVE", "PLAY", "FAULT", "GAME_OVER"]
const STATE_PLAY: int = 4
## Shot name: [scene or camera view, seconds, player, opponent, random seed]
const SHOTS := {
	"menu": ["menu", 8.0, "", "", 0],
	"broadcast_a": ["broadcast", 150.0, "alcaraz", "sinner", 11],
	"broadcast_b": ["broadcast", 150.0, "djokovic", "medvedev", 22],
	"courtside": ["courtside", 90.0, "nadal", "zverev", 33],
	"elevated": ["elevated", 70.0, "sinner", "alcaraz", 44],
	"overhead": ["overhead", 60.0, "medvedev", "djokovic", 55],
	"player": ["player", 70.0, "zverev", "nadal", 66],
}
## 3D resolution relative to the video: supersampling, which only costs recording time
const SUPERSAMPLING: float = 1.5

var _log: FileAccess


func _initialize() -> void:
	_run.call_deferred()


func _run() -> void:
	var name: String = OS.get_cmdline_user_args()[0]
	var shot: Array = SHOTS[name]
	_log = FileAccess.open(OS.get_cmdline_user_args()[1], FileAccess.WRITE)

	root.get_node("GraphicsSettings").select_preset(ULTRA_PRESET)
	root.scaling_3d_mode = Viewport.SCALING_3D_MODE_BILINEAR
	root.scaling_3d_scale = SUPERSAMPLING
	seed(shot[4])

	if shot[0] == "menu":
		change_scene_to_file("res://scenes/menus/main_menu/main_menu_with_animations.tscn")
		await process_frame
		await process_frame
		_hide_banners()
		await _wait(shot[1])
		quit()
		return

	var game_data: Node = root.get_node("GlobalGameData")
	game_data.set_match_players(
		load(PLAYERS_DIR + shot[2] + ".tres"), load(PLAYERS_DIR + shot[3] + ".tres")
	)
	root.get_node("UiSettings").set_camera_view(VIEWS[shot[0]])
	change_scene_to_file("res://scenes/match/tennis_match.tscn")
	await process_frame
	await process_frame
	var match_manager = current_scene.match_manager
	for player in [match_manager.player0, match_manager.player1]:
		player.ball_hit.connect(_on_ball_hit)
	_watch_states(match_manager)
	await _wait(shot[1])
	_event("end")
	quit()


## Hides the banner that announces the music playing.
func _hide_banners() -> void:
	for node in root.find_children("*", "PanelContainer", true, false):
		var script: Script = node.get_script()
		if script and script.get_global_name() == &"NowPlayingBanner":
			node.visible = false
			node.process_mode = Node.PROCESS_MODE_DISABLED


## Waits `seconds` of video time.
func _wait(seconds: float) -> void:
	await create_timer(seconds, true, false, true).timeout


var _hits: int = 0
var _last_state: int = -1


func _watch_states(match_manager) -> void:
	while true:
		await physics_frame
		var state: int = match_manager.current_state
		if state != _last_state:
			if _last_state == STATE_PLAY:
				_event("rally_end")
			if state == STATE_PLAY:
				_hits = 0
			_last_state = state
			_event("state %s" % STATE_NAMES[state])


func _on_ball_hit(_a: Variant = null, _b: Variant = null, _c: Variant = null) -> void:
	_hits += 1


func _event(what: String) -> void:
	# One process frame is 1/60 s of video
	_log.store_line("%7.2f  %-14s hits %d" % [Engine.get_process_frames() / 60.0, what, _hits])
	_log.flush()

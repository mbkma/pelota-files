## Screenshot of the tournament draw of the game (for the README):
##   godot --path pelota --windowed --resolution 1600x900 -s draw_shot.gd -- <png>
extends SceneTree

func _initialize() -> void:
	_run.call_deferred()


func _run() -> void:
	root.get_node("GraphicsSettings").select_preset(3)
	var game_data: Node = root.get_node("GlobalGameData")
	var players: Array = game_data.get_ranked_players()
	game_data.start_tournament(players[2])
	# Plays the first two rounds, so that the draw shows results
	for i in 2:
		game_data.tournament.simulate_player_match()
	change_scene_to_file("res://scenes/tournament/tournament_screen.tscn")
	for i in 20:
		await process_frame
	root.get_texture().get_image().save_png(OS.get_cmdline_user_args()[0])
	quit()

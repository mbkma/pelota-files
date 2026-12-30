# Pelota improvement ideas

Top five improvements for gameplay, immersion, and graphics and animation, each list in order of
priority. Based on reading the game's code and assets on 2026-12-26, not on playtesting. Paths are
relative to the game's repository (`pelota/`).

## Gameplay

Points 1, 2, 3 and 5 were implemented on 2026-12-26; what is left is listed under each point.

### 1. Lobs and smashes

Done: a lob button for humans (F, I or B) and lobs by the AI, low over an opponent at the net and high
to win time when stretched; smashes with a high pace that suffer from bad positioning, bad timing and
distance from the net. Players run back for a lob that lands behind them.

- Left: a motion-captured smash (the swing is cut from the serve) and a jump for a lob just out of
  reach.

### 2. Difficulty levels

Done: Beginner, Easy, Normal and Hard (`scenes/player/ai/difficulty`), picked in the player select
menu or the gameplay options, and help with timing and positioning. The players' stats stay as they
are, and matches between two CPU players always use Normal.

- Left: tuning the levels with real players; so far only a simulated player has tried them.

### 3. An AI that adapts and plays the score

Done: the AI remembers where the opponent serves and hits and leans there, plays to the weaker side,
repeats what won points (`OpponentMemory`), risks more or less by the score
(`PlayerMentalState.boldness`) and follows a wide serve or shot into the open court.

- Left: remembering a human opponent from one match to the next.

### 4. Shorter match formats

Sets always go to six games (`Score.GAMES_PER_SET`), and the length can only be chosen in the
tournament, as a number of sets. A quick match is always `GlobalGameData.DEFAULT_BEST_OF_SETS`.

- Let quick matches choose the number of sets.
- Add short sets to four games, no-ad scoring and a single match tiebreak to ten points.
- Make games per set part of `Score` instead of a constant, so that saved matches keep their format.

### 5. Training with goals

Done: five lessons, which the tutorial pages start with "Try It", and six drills (serve targets,
returns, volleys, smashes, passing shots, changing direction), each with points, medals, the reason
for a miss, the timing and a saved best result. A drill is a resource: add one in
`scenes/training/drills` and list it in `drill_catalog.tres`.

Three more play whole rallies with a partner (cross-court then down the line, approach and volley, serve
plus one). Their strokes are the `steps` of the drill, see `scenes/training/drills/rallies`.

- Left: check the medals of the rally drills with real players; they were set with bots.

## Immersion

Implemented on 2026-12-26; what is left is listed under each point.

### 1. Sound on the court

Done: bounces, the net and its cord (`BallSounds`), footsteps and shoe squeaks (`StepSounds`), all of
them and the strokes with a place on the court.

- Left: other surfaces than hard court.

### 2. Players who react

Done: fist pump, roar, a look at the strings and a dropped head from motion capture, with faces to go
along. `PlayerReactions` chooses by the importance of the point and `PlayerMentalState`.

- Left: a thrown racket, and more than one clip per mood.

### 3. A crowd that follows the match

Done in `CrowdDirector`: gasps in long rallies, a hush before big points, groans at double faults, set
and match points, aces and comebacks, and a favorite.

### 4. Rituals between points and at the end

Done: players sit on their benches at the changeover (`Changeover`), shake hands at the net, the winner
waves and lifts the trophy after a final (`MatchCeremony`), and ball kids fetch the balls (`BallKids`).

- Left: ball kids who hand the server a ball or a towel, and a handshake with the umpire.

### 5. Automatic TV replays

Done: `TvReplay` shows the end of great points in slow motion from the court, and `CloseCall` where a
ball close to the line landed. Both can be skipped.

## Graphics and animation

Implemented on 2026-12-26; what is left is listed under each point.

### 1. Lunges, slides and stretched strokes

Done without new captures, on top of the played stroke: `ReachModifier` stretches the racket arm to
the ball and `FootworkModifier` adds the lunge, the deep knee bend for a low ball and the slide. How
far depends on how far the ball misses the swing (`Player._stretch_for_ball()`).

- Left: captured clips of a wide lunge, a slide and a dig, if the added motion does not look good
  enough. A slide is rare: players are seldom still fast at contact.

### 2. More players at Medvedev's level

A one-handed backhand is captured (from Dimitrov) and swung by all nine players who hit one. Everyone
without strokes of their own swings those of a player of the same playing style
(`RosterBuilder.STROKE_STYLES`).
The top 20 hit forehands, backhands and serves of their own, most in two or more captured versions, one picked for
every ball (`StrokeClip.version`). Balls reached only at full speed are hit with a running forehand or a running
two-handed backhand (`StrokeClip.Stance.RUNNING`), the same for all players.
The racket of nearly every captured forehand, backhand, slice and serve follows the one tracked in its video
(`tools/mocap/track_racket.py`): the head trails the hand until just before contact, whips through the ball and wraps
around the body in the finish. The other strokes swing the average of the tracked ones.

- Left: a frontal headshot of Vacherot in `other/pelota-faces`, whose face is still unpainted; a second serve of Fils;
  volleys, slices and drop shots of their own for the players ranked 11 to 20, who mostly borrow them; a one-handed
  running backhand.

### 3. Faces and cloth that move

Done: `FaceModifier` (eyes, blinking, effort, heavy breathing), `ClothMotion` (shirt, shorts and hair
swing in the vertex shader, so the bodies need no extra bones) and a net that gives.

### 4. Light that belongs to the stadium

Done: baked light with probes for a day and a night session, a reflection probe over the court, and
four floodlights. A quick match offers the night session in the player selection; in a tournament
every other round is played at night.

- After changing the stadium's meshes or lights, bake again (see `Stadium.day_light`).

### 5. The look of a TV broadcast

Done: depth of field, a motion streak behind the ball and the racket, and a color grade for day and
night, each with a graphics setting that is off in the low preset.

## Also noticed

The "Camera Shake" video option appears to do nothing: no game code reads its setting.

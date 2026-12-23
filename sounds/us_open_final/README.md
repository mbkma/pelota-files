# Sounds from the 2025 US Open final

Cut from the broadcast audio of *Jannik Sinner vs. Carlos Alcaraz, 2025 US Open Final*
(`testing/us_open_final/*.ogg`) where the commentators are silent. 48 kHz, 16 bit, mono WAV.

- **racket_hits**: the impact with its stadium echo, 350 ms; peak -1 dBFS.
- **shoe_squeaks**: shoe squeaks while moving, until they fade into the background; peak -3 dBFS.
- **grunts/alcaraz**: Carlos Alcaraz's grunts with the racket hit, until the grunt fades; peak -1 dBFS.
- **net**: balls running into the net (with its rattle) and a let serve clipping the net cord;
  peak -3 dBFS.
- **racket_hits/shoe_squeak_***: a shoe squeak on the run and then the racket hit, padded with
  silence in front so that the hit is at 0.5 s; peak -3 dBFS.
- **racket_hits/racket_slice_***: slices, cut and cleaned like the racket hits; peak -1 dBFS.
- **umpire**: the chair umpire's calls (named by the score), with the crowd behind them: 0.3 s
  of crowd fading in before the voice and a 0.5 s fade-out, so they blend into the crowd sound;
  peak -3 dBFS.
- **crowd**: applause after points, starting about 0.6 s before the crowd roars (short: 2-5 s,
  medium: 5-10 s, big: about 10 s and more; peak -3 dBFS), and ambience between points
  (all equally loud, -25 dBFS RMS, so that they can follow each other).

Racket hits, slices and shoe squeaks had the steady crowd noise removed (spectral subtraction
against the 0.4 s before them); crowd clips are unprocessed apart from fades.

**Before using them in the game, check the license**: this is broadcast audio of a commercial
event, which is not free to redistribute.

## Sources

| File | Time in the match | Length |
|---|---|---|
| `racket_hits/racket_hit_01.wav` | 0:04:09.170 | 0.35 s |
| `racket_hits/racket_hit_02.wav` | 2:13:49.380 | 0.35 s |
| `racket_hits/racket_hit_03.wav` | 1:06:34.591 | 0.35 s |
| `racket_hits/racket_hit_04.wav` | 2:08:10.651 | 0.35 s |
| `racket_hits/racket_hit_05.wav` | 1:21:12.177 | 0.35 s |
| `racket_hits/racket_hit_06.wav` | 1:36:09.884 | 0.35 s |
| `racket_hits/racket_hit_07.wav` | 2:13:51.673 | 0.35 s |
| `racket_hits/racket_hit_08.wav` | 2:10:13.353 | 0.35 s |
| `racket_hits/racket_hit_09.wav` | 2:07:59.219 | 0.35 s |
| `racket_hits/racket_hit_10.wav` | 1:11:25.948 | 0.35 s |
| `racket_hits/racket_hit_11.wav` | 1:21:43.731 | 0.35 s |
| `racket_hits/racket_hit_12.wav` | 0:51:39.839 | 0.35 s |
| `racket_hits/racket_hit_13.wav` | 0:37:17.954 | 0.35 s |
| `racket_hits/racket_hit_14.wav` | 1:26:06.209 | 0.35 s |
| `racket_hits/racket_hit_15.wav` | 2:12:35.786 | 0.35 s |
| `racket_hits/racket_hit_16.wav` | 0:59:17.408 | 0.35 s |
| `shoe_squeaks/shoe_squeak_01.wav` | 0:58:17.740 | 0.58 s |
| `shoe_squeaks/shoe_squeak_02.wav` | 0:58:12.636 | 0.50 s |
| `shoe_squeaks/shoe_squeak_03.wav` | 0:26:46.687 | 0.48 s |
| `shoe_squeaks/shoe_squeak_04.wav` | 2:12:34.039 | 0.60 s |
| `shoe_squeaks/shoe_squeak_05.wav` | 0:04:22.609 | 0.48 s |
| `shoe_squeaks/shoe_squeak_06.wav` | 0:51:37.861 | 0.51 s |
| `shoe_squeaks/shoe_squeak_07.wav` | 2:10:21.482 | 0.52 s |
| `shoe_squeaks/shoe_squeak_08.wav` | 1:26:23.033 | 0.60 s |
| `shoe_squeaks/shoe_squeak_09.wav` | 1:56:51.442 | 0.60 s |
| `shoe_squeaks/shoe_squeak_10.wav` | 0:59:19.156 | 0.60 s |
| `shoe_squeaks/shoe_squeak_11.wav` | 0:37:18.537 | 0.60 s |
| `shoe_squeaks/shoe_squeak_12.wav` | 1:51:36.402 | 0.45 s |
| `shoe_squeaks/shoe_squeak_13.wav` | 0:39:29.637 | 0.60 s |
| `shoe_squeaks/shoe_squeak_14.wav` | 0:04:23.465 | 0.21 s |
| `shoe_squeaks/shoe_squeak_15.wav` | 0:51:48.156 | 0.60 s |
| `shoe_squeaks/shoe_squeak_16.wav` | 1:44:17.167 | 0.40 s |
| `crowd/applause_short_01.wav` | 0:04:31.850 | 3.45 s |
| `crowd/applause_short_02.wav` | 1:01:48.950 | 3.30 s |
| `crowd/applause_short_03.wav` | 0:19:03.050 | 3.90 s |
| `crowd/applause_short_04.wav` | 1:01:51.800 | 3.45 s |
| `crowd/applause_short_05.wav` | 1:25:44.650 | 5.65 s |
| `crowd/applause_short_06.wav` | 0:42:32.050 | 5.15 s |
| `crowd/applause_medium_01.wav` | 0:49:08.650 | 5.85 s |
| `crowd/applause_medium_02.wav` | 2:11:45.750 | 6.60 s |
| `crowd/applause_medium_03.wav` | 1:02:03.450 | 10.50 s |
| `crowd/applause_medium_04.wav` | 1:21:16.100 | 8.65 s |
| `crowd/applause_medium_05.wav` | 0:09:01.600 | 9.65 s |
| `crowd/applause_medium_06.wav` | 0:26:23.100 | 7.90 s |
| `crowd/applause_medium_07.wav` | 2:14:22.350 | 6.00 s |
| `crowd/applause_medium_08.wav` | 1:23:31.850 | 9.25 s |
| `crowd/applause_big_01.wav` | 1:11:35.400 | 9.80 s |
| `crowd/applause_big_02.wav` | 2:10:22.350 | 13.65 s |
| `crowd/applause_big_03.wav` | 2:11:59.900 | 12.95 s |
| `crowd/applause_big_04.wav` | 1:05:06.400 | 22.25 s |
| `crowd/applause_big_05.wav` | 1:36:24.250 | 12.35 s |
| `crowd/applause_big_06.wav` | 1:37:54.700 | 13.45 s |
| `crowd/applause_big_07.wav` | 1:12:54.550 | 10.80 s |
| `crowd/applause_big_08.wav` | 2:03:22.800 | 15.20 s |
| `crowd/ambience_01.wav` | 0:00:28.250 | 8.30 s |
| `crowd/ambience_02.wav` | 0:08:44.600 | 8.95 s |
| `crowd/ambience_03.wav` | 0:10:38.150 | 15.20 s |
| `crowd/ambience_04.wav` | 0:24:43.650 | 32.25 s |
| `crowd/ambience_05.wav` | 0:26:09.050 | 12.35 s |
| `crowd/ambience_06.wav` | 0:51:21.100 | 8.65 s |
| `grunts/alcaraz/alcaraz_grunt_01.wav` | 1:06:34.541 | 1.40 s |
| `grunts/alcaraz/alcaraz_grunt_02.wav` | 2:08:10.601 | 1.50 s |
| `grunts/alcaraz/alcaraz_grunt_03.wav` | 1:21:12.127 | 1.45 s |
| `grunts/alcaraz/alcaraz_grunt_04.wav` | 1:11:25.898 | 1.50 s |
| `grunts/alcaraz/alcaraz_grunt_05.wav` | 0:51:48.106 | 1.50 s |
| `net/net_ball_01.wav` | 0:02:02.550 | 0.70 s |
| `net/net_ball_02.wav` | 0:02:49.080 | 0.67 s |
| `net/net_cord_let_01.wav` | 0:04:31.330 | 0.37 s |
| `racket_hits/racket_slice_01.wav` | 0:26:45.773 | 0.35 s |
| `racket_hits/racket_slice_02.wav` | 0:26:46.665 | 0.35 s |
| `umpire/0-15.wav` | 0:09:06.988 | 2.76 s |
| `umpire/15-0.wav` | 1:25:46.409 | 2.17 s |
| `umpire/15-15.wav` | 1:23:31.550 | 2.30 s |
| `umpire/15-40.wav` | 1:21:20.632 | 4.12 s |
| `umpire/30-0.wav` | 0:26:27.734 | 3.27 s |
| `umpire/40-40.wav` | 0:03:42.550 | 1.10 s |
| `umpire/please.wav` | 2:11:49.253 | 3.10 s |
| `umpire/30-30.wav` | 0:14:31.150 | 2.26 s |
| `umpire/40-15.wav` | 0:18:00.350 | 2.05 s |
| `umpire/15-30.wav` | 0:21:45.100 | 2.10 s |
| `umpire/40-30.wav` | 0:23:16.150 | 1.45 s |
| `umpire/30-40.wav` | 0:30:53.950 | 2.05 s |
| `umpire/40-0.wav` | 0:39:25.800 | 2.00 s |
| `umpire/30-15.wav` | 0:17:21.400 | 2.10 s |
| `umpire/0-30.wav` | 0:21:02.000 | 1.85 s |

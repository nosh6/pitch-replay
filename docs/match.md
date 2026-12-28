# Analyse a whole match

`extract` needs a hand-made calibration and suits one passage. `match` handles a
full broadcast, on one condition: the main camera stays on its platform and only
turns and zooms. Every other shot (close-ups, replays, graphics) is recognised as
foreign and left out.

```bash
uv pip install -e ".[dev,extract,match,numbers]"
pitch-replay match scan MATCH.mp4 --setup match.json -o build/scan
pitch-replay match kits MATCH.mp4 --setup match.json --scan build/scan -o kits.pt
pitch-replay match clips MATCH.mp4 --setup match.json --scan build/scan -o build/clips
pitch-replay match stats build/clips/* --setup match.json -o build/stats.json
pitch-replay match report build/stats.json -o build/report.html
```

- `scan` is the slow step: about 3 to 4 analysed frames a second on four
  processor cores. It saves every minute of video, resumes after an interruption,
  and takes `--start` and `--end` (seconds) so that several computers can share a
  match. Give all their folders to `clips --scan`.
- `kits` is optional. Under a stand, half the pitch may be in shadow, where a
  white shirt looks darker than a navy one in the sun. This step takes the people
  whose colour is clear once the light is evened out, and trains a small network
  on them (under a minute). Name the result as `kit_weights` in the setup.
- `clips` writes one ordinary extraction folder per continuous shot. `view`,
  `render`, `stats` and `web` open them. Their times count from the start of the
  whole video.
- `stats` writes team figures over all clips.
- `report` puts them on one web page that works offline (`--lang fr` for French).

## The setup file

Paths are relative to the file itself.

| Key | Meaning |
| --- | --- |
| `camera` | JSON of `Camera`: position, lens, pitch size, crown of the pitch |
| `scenery` | known views saved by `Scenery.save` |
| `people_weights`, `people_map` | RF-DETR model exported to ONNX, and its class numbers |
| `ball_weights`, `ball_map` | optional second model, used for the ball only |
| `stock_ball` | `true` when the ball model has the stock COCO weights |
| `every` | analyse one source frame in N; 4 gives 6 a second from 24 |
| `ignore` | overlays such as a logo, as fractions of the image: x1, y1, x2, y2 |
| `kits` | CIELAB torso colour of `home` and `away`, valid for the whole match |
| `kit_weights` | network made by `match kits`; without it, the colours decide |
| `names`, `half_time_s`, `home_attacks` | team names, half-time, and direction before it |
| `from_s` | ignore the video before this moment |
| `max_clip_s` | longest clip; a longer shot is cut into equal parts |
| `events`, `phases` | optional hand-coded CSV files, in seconds of the video. In `phases`, `team` is the side putting in or throwing, and an optional `outcome` tells how a scrum ended for it: `won`, `lost`, `penalty_won`, `penalty_lost` or `reset` |
| `visits` | optional CSV file about 22 entries watched by a person: `t` (any moment of the entry), `possession` (`home`, `away` or empty) and `note`, shown in the report |

A machine without a desktop also needs the system packages `libegl1` and `libgl1`.

Weights and footage stay out of the repository.

## How the camera is found

A camera that never moves leaves four unknowns per frame: three angles and the
zoom. Local features of the stands are matched with views whose pose is known,
which gives the four values and rejects other cameras. The painted lines then
refine them. The position of the camera, the size of the pitch and its crown are
measured once, from frames spread over the whole field. There is no command for
that first measurement yet: it was done with a script for the test match.

## What the figures mean

- **Territory and 22 entries** follow where play is: the ball when it is seen,
  otherwise the thickest group of players. An entry counts for the team attacking
  that goal line, whoever holds the ball.
- **In play** is estimated from how fast players move. It is not the referee's
  clock.
- **Running** uses only the player-minutes that were filmed and tracked. Compare
  teams with it; do not read it as a player's match total.
- Players are not identified. Track numbers restart in every clip.

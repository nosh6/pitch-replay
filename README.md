# pitch-replay

An interactive rugby union replay from tracking data: moving dots on an
anti-aliased pitch, possession, territory and 22 entries, pass counts, trails, heatmaps, team shape,
and speed and distance per track. Football clips are still supported. The same renderer feeds the window and
1080p MP4 export. No GPU, trained model or footage is needed to see a replay.
For any questions email me at: henrysujar@gmail.com

![Rugby demo with space control, defensive lines and speed labels](docs/images/demo.png)

## Five-minute quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```sh
git clone https://github.com/Sujar-Henry/pitch-replay.git
cd pitch-replay
uv venv --python 3.12
uv pip install -e ".[dev]"
uv run --no-editable pitch-replay demo
```

The demo replays ten scripted seconds of fifteen-a-side rugby and needs no
network. `demo --sport football` fetches ten seconds of open Metrica football
data instead; if unavailable, it uses a deterministic synthetic clip, as does
`demo --sport football --offline`. The clip is saved to `build/demo`. Python 3.11+ is supported;
3.12 is the tested development environment. Downloads and converted clips are
cached in `~/.cache/pitch-replay` by default. Set `PITCH_REPLAY_CACHE` to an
absolute directory to override it. The cache works from any working directory;
no third-party data or footage is bundled. The football offline demo scripts transfers
between three players on each team so possession and pass counts change.

SkillCorner's open feed includes extrapolated positions. kloppy 3.19 drops
its detection flags, so `import_open_data` restores those flags from the
file kloppy already cached before converting the clip, without a second
download. When kloppy supplies the flags, restoration is skipped. Direct `clip_from_kloppy` calls
with SkillCorner datasets must preserve player `other_data["is_detected"]`
and frame `other_data["ball_is_detected"]`; datasets without that visibility
provenance are rejected rather than treated as measured.

## Rugby

`demo`, `calibrate` and `extract` default to rugby; pass `--sport football` for
football. The pitch follows World Rugby Law 1: 100 × 70 m with 10 m in-goals,
drawn with 22 m, 10 m, 5 m and 15 m lines and posts. Fields vary, so
`calibrate` accepts `--pitch-length`, `--pitch-width` and `--in-goal`.
`import` still reads football only: no open rugby feed with pitch coordinates
is wired in.

For a rugby clip, `stats` adds a `rugby` block per team:

| Key | Meaning |
| --- | --- |
| `entries_22`, `entries_22_difference` | Ball crossing into the opposition 22, and entries made minus entries conceded |
| `territory_share` | Share of ball frames in the opposition half |
| `phases`, `metres_per_phase`, `gain_line_rate` | Ruck to next ruck with the ball kept: ground gained, and how often it is positive |
| `metres_per_phase_by_ruck_zone`, `next_ruck_same_zone_rate` | The same gain by where the phase started, and how often play stays in that zone |
| `rucks_won`, `mean_ruck_seconds`, `fast_ruck_share` | Rucks played from, time the ball rests there, share under three seconds |
| `carries`, `metres_carried` | Spells with the ball that advance at least one metre |
| `mean_pass_depth_m` | How far behind the passer the ball is received |
| `kicks`, `kicks_retained`, `turnovers_conceded` | Changes of holder over 15 m forward; other changes of team |

The choice of 22-entry difference, metres by ruck location, gain line, ruck
speed and pass depth follows [Sam Larner's analysis](https://samlarner.substack.com/).
His other key measures need events that positions do not contain. Code them by
hand and pass `stats CLIP --events events.csv`:

```csv
t,team,type
4.0,home,dominant_carry
6.5,home,penalty_won
41.0,home,penalty_goal
```

`t` is seconds from the start of the clip and `team` is the team doing the thing.
Types are `try`, `penalty_try`, `conversion`, `penalty_goal`, `drop_goal`,
`entry_22`, `penalty_won`, `carry`, `dominant_carry`, `clean_break`,
`defender_beaten`, `lineout_won` and `lineout_lost`. The `events` block then gives
points, tries and positive outcomes (a try or a penalty won) per 22 entry,
dominant carry rate, clean breaks, defenders beaten and lineout success. Entries
come from the ball track unless the file has `entry_22` rows, which replace it.
Code `carry` for ordinary carries only; dominant ones are added to the total.
Points count for an entry up to ten seconds after the ball leaves the 22, and a
kick at goal counts for the entry that earned it.

These are inferences from positions, not official counts. A ruck is a ball that
rests within a metre for at least a second with both teams around it, so scrums
and stationary mauls count too. Zones are wide (outside the 15 m lines), middle
(the central 15 m) and edge (between). A same-team transfer 5 to 15 m forward is
neither a pass nor a kick. The defensive line is the median of the team, which
ignores the back three, and needs ten observed players. There is no goalkeeper
rule. Direction-dependent values are null while attacking directions are unknown.

## Commands

```sh
uv run --no-editable pitch-replay demo --offline --no-view -o build/demo
uv run --no-editable pitch-replay import metrica --match-id 1 --start 0 --end 60 -o build/open
uv run --no-editable pitch-replay import skillcorner --match-id 1925299 --start 0 --end 60 -o build/open
uv run --no-editable pitch-replay view build/demo --control --lines --labels speed
uv run --no-editable pitch-replay stats build/demo
uv run --no-editable pitch-replay render build/demo -o build/demo.mp4 --trails --shape --control --lines --labels speed
uv run --no-editable pitch-replay render build/demo -o build/pitch.mp4 --size 1280x720 --start 1 --end 5 --heatmap home --no-hud --no-labels
```

Video export uses the stock `imageio-ffmpeg` wheel and its bundled executable;
no encoder build is needed. `imageio_ffmpeg.get_ffmpeg_exe()` resolves it and
honours `IMAGEIO_FFMPEG_EXE` if you supply a different FFmpeg with `libx264`.
The exporter does not change the environment or gate executables by licence.
Encoding uses H.264 (`libx264`), CRF 16, preset medium, `yuv420p`, and the clip's
frame rate. Dimensions must be positive and even. Import and export windows
are start-inclusive and end-exclusive, with nonnegative finite seconds and
an end no earlier than the start; bounds beyond the clip clamp to its end.
Failed exports leave no partial video and preserve any existing destination.

The licence rule is **no imported Python dependency under GPL/AGPL**. The
BSD-licensed imageio-ffmpeg Python wrapper runs the wheel's GPL FFmpeg build
as a separate program. Redistributors must follow that executable's licence
or supply their own appropriately licensed build. See the
[dependency notes](docs/dependencies.md) and [FFmpeg licensing](https://ffmpeg.org/legal.html).

## Browser player

```sh
uv run --no-editable pitch-replay web build/tracking -o build/player --title "My clip"
```

`web` turns an extracted folder into a page that plays the footage with what the
extraction saw drawn over it: boxes and track numbers, pitch lines, paths, a map
from above, and the detections that were discarded. Open `build/player/index.html`;
no server is needed. Click a player to follow a
track, and a second one to measure the distance between them as the clip plays.
Speeds are one-second averages, and are left out where a track is interrupted. Space plays, the arrows move
one frame, and Shift with the arrows moves one second. `--lang fr` gives a French
page and `--video PATH` points to footage that moved. The folder holds a re-encoded
copy of the footage without sound, so share it only if you may share the footage.
Give several folders to get one page with a list of sequences, ordered and named by
their start in the footage.
Folders extracted before this command existed have no pitch lines or discarded
detections; extract again to add them.

## Window controls

| Key | Action |
| --- | --- |
| Space | Pause / resume |
| Left / Right | Seek −5 / +5 seconds |
| Up / Down | Faster / slower: 0.25×, 0.5×, 1×, 2×, 4×, 8× |
| 1 / 2 / 3 / 4 | Set 0.5× / 1× / 2× / 4× |
| R | Restart |
| L | Cycle labels: track ID / smoothed speed / off |
| C | Toggle nearest-player space control |
| D | Toggle defensive lines |
| T | Toggle trails |
| H | Cycle heatmap off / home / away |
| S | Toggle team shape |
| I | Toggle HUD |
| Left click | Select a track; empty pitch clears selection |
| Esc | Quit |

Resize the window to change the render size. Playback clamps at the ends
and pauses at the last frame. Hollow faded rings show unobserved positions.

## How it fits together

Importers and the synthetic demo produce a `Clip`: metadata plus a typed
frames table. See [the tracking contract](docs/tracking-format.md) for the
versioned JSON/Parquet schema, centre-origin metre coordinates, visibility
semantics and shot segments. Stats consume the clip. `Renderer` draws one RGB
image; pygame displays it, and the exporter pipes it to FFmpeg. Replace an
importer or add a renderer panel without bringing video models into the viewer.

The HUD's possession share and pass counts are running totals through and
including the displayed frame, precomputed so seeking works in either
direction. Possession percentages count only frames with a known owner;
no ownership data yet is shown as a dash. Same-team ownership changes count
as passes, ignoring no-owner frames between them. `stats` / `stats.summary()`
keep reporting whole-clip totals. Heatmaps also cover the whole clip;
selected-track speed and distance reflect the displayed frame. Team hulls
and trails use observed samples in usable frames, with trails broken at gaps.
A zero-frame clip draws a normal empty pitch.

## Position statistics

`view` and `render` accept `--control`, `--lines` and `--labels id|speed|off`;
`--no-labels` is an alias for `--labels off`. The full HUD shows `SPACE (visible now)`
and `SHAPE (now)` for the current frame. The compact side-by-side HUD adds
space shares when control is on. `stats` prints whole-clip team means,
separate shape (`frames_measured`), line (`line_frames`) and space (`space_frames`)
frame counts, smoothed top speed and sprint counts per track as JSON;
a single line on stderr says whether attacking directions come from metadata,
were inferred, or are unknown. Undefined JSON measurements are null.

Space control assigns each visible one-metre cell to its nearest observed
player. It is nearest-player, not a physical model: acceleration, facing,
velocity and reaction time are ignored. It needs at least three observed
players per team. Exact ties stay unassigned; shares use all visible cells,
so they can sum to less than 100%. Control tints fall back to warm home / cool away when translucent kit colours
are too similar; HUD swatches identify the pair. Extracted camera footprints limit shading;
missing camera coverage hides control. Open tracking without a view table
uses the full pitch only when `source_video` is null. Older extracted folders
with `source_video` but no `view.parquet` have unknown coverage: control and
lines stay hidden. Re-extract them to obtain camera footprints.

The rest of this section describes football where the two sports differ; see
[Rugby](#rugby) for the defensive line, passes and goalkeeper rule.

Team shape is of the players in shot (`n` is shown): width is the y extent,
length is the x extent, and area is the convex hull area. At least four players
must remain. When directions are known, the deepest player is excluded only
inside his own penalty area and at least three metres behind the next player.
Direction is explicit in `home_attacks`, or inferred from the median team mean-x
difference (at least three metres, with four observed players per team).
Each 10-second window with at least 25 valid frames must agree in sign and
have at least a three-metre median separation. A change of ends or ambiguous
window leaves direction unknown. Inferred lines carry `*`, and both HUDs say
"direction inferred". Interleaved teams may leave direction unknown.

Defensive-line height is the deepest remaining player's distance from his own
goal line. Lines are hidden when the back line may be out of shot: extracted
views must contain points five metres behind the candidate line at both
touchlines (0.5 m inside each touchline). On a typical broadcast camera
defensive lines are often hidden because this full-width rear margin is
out of shot. This conservative visibility margin is a heuristic, not proof
every defender is visible.
Unknown direction also hides lines. Set `extract --home-attacks left|right`
when known; right means home attacks toward +x. A single direction applies to
the whole clip; split clips at changes of ends.

Speed labels show whole numbers with a smaller `km/h` unit, pale cyan below
the sprint threshold and amber at or above it. The HUD identifies the label
mode as `labels: speed (km/h)`. Speeds come from centred displacement over a 0.6-second
window, requiring every intervening frame to be present, observed and usable.
Window edges, gaps and speeds above 12 m/s are blank. Sprints merge above-threshold samples separated only by unknown (NaN)
speeds; any measured speed below 7 m/s splits a run. At least one second of
measured above-threshold frames is required; unknown time does not count. Short bursts and sharp
turns can be reduced by smoothing. Selected-track sprint counts cover the
whole clip and are labelled accordingly. All new statistics use home/away
observations only; unknowns, referees, balls and carried positions contribute
nothing.

## Limits

Measurements cover tracks **while on screen**, not an entire match or a
named player's total. Carried positions draw faded and add no statistics.
Missing frames, unusable camera segments and implausible jumps add no speed
or distance. Empty frames and clips without a ball remain valid; possession
is unknown when no observed player is near an observed ball. The nearest
player heuristic and rough ownership-change pass counts are not reliable
event annotations. A team needs three noncollinear observed players for a hull.

The optional extractor now supports assisted pitch calibration, shot cuts,
RF-DETR detection, tracking in metres, team colours, ball paths and source annotation.
Use a continuous main-camera wide shot and check the mapping; no named identity,
offside or event recognition is implemented.

## Extract your own clip

```sh
uv pip install -e ".[dev,extract]"
uv run --no-editable --extra extract pitch-replay calibrate YOUR_CLIP.mp4 -o build/calibration.json
uv run --no-editable --extra extract pitch-replay extract YOUR_CLIP.mp4 -o build/tracking --calibration build/calibration.json
uv run --no-editable pitch-replay view build/tracking
uv run --no-editable --extra extract pitch-replay render build/tracking -o build/side.mp4 --side-by-side
```

Bring your own footage; its rights are your responsibility. The far touchline
is negative y, at the top of the rendered pitch; near is positive y. Calibration
anchors default to every four seconds. [The walkthrough](docs/extract.md)
explains controls, CPU/GPU selection, caches, optional model adapters and limits.
Side-by-side export defaults to 3840×1080 and uses numpy composition with the
same stock FFmpeg/libx264 pipe as pitch-only export. Each pane is 1920×1080;
source annotations are drawn after resizing and the pitch has a compact HUD.
Display colours preserve readable contrast; original kit colours stay in metadata.
Pre-placed calibration points require clicks, nudges or Enter confirmation.
Geometric validation rejects degenerate/reflected fits and high leave-one-out
error; four-point fits and one-sided propagation report unknown error.
Unusable segments distinguish camera-away shots from missing pitch mapping. [Extension examples](docs/extending.md)
cover detectors, pitch mappers, stats and renderer layers.

## Analyse a whole match

When one fixed camera films the match, `match` follows it by itself, skips
close-ups and graphics, and gives statistics over all the wide shots. It needs a
measured camera and a set of known views; [the guide](docs/match.md) explains
both, what the figures mean and what they cannot say.

## Licence and troubleshooting

The project is MIT. Neither the default nor extract install imports a GPL/AGPL
Python dependency. LGPL pygame-ce is allowed; the GPL FFmpeg executable runs as
a separate program and has its own redistribution obligations. No model weights
or footage are bundled. [Dependency licences](docs/dependencies.md) include the
optional environment. User-installed AGPL adapters are a separate explicit opt-in.

On some macOS setups files in `.venv` are hidden, so Python ignores an editable
install's `.pth` file and reports `No module named pitch_replay`. Run
`uv run --no-editable --extra extract ...` (omit `--extra extract` for the viewer).
Pytest also sets `pythonpath = ["src"]`. `uv run` synchronizes selected extras;
use `--extra extract` or `--no-sync` after installing extraction dependencies.
For headless windows set `SDL_VIDEODRIVER=dummy`; interactive calibration still
needs a normal display.

## Development

Run the tests from the repository root:

```sh
SDL_VIDEODRIVER=dummy uv run --no-editable --extra extract pytest -q
uv run --no-editable --extra extract pytest -m models -q
uv run --no-editable pytest -m network -q
```

The live download test uses a fresh temporary cache and is deselected by default; the renderer budget test
runs by default (threefold allowance under `CI`). No display is needed for
tests. Development used kloppy 3.19.1, skia-python 144.1, pygame-ce 2.5.8 and
imageio-ffmpeg 0.8.1; resolved versions are in `uv.lock`.

Non-editable development runs watch `src/**/*.py` in uv's build cache key, so
source changes rebuild the local wheel. If an older cached install persists,
run `uv pip install --refresh-package pitch-replay --reinstall-package pitch-replay ".[dev,extract]"`.

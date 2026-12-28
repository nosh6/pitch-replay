"""Command-line entry point for the viewer half of pitch-replay."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import re
import sys

from kloppy.exceptions import KloppyError

from .events import load_events, summary as event_summary
from .export import render_video
from .importers import import_open_data
from .renderer import RenderOptions
from .sports import DEFAULT_PITCHES, SPORTS
from .stats import summary
from .synthetic import synthetic_clip
from .tracking import load_clip, save_clip
from .viewer import run_viewer
from .web import LANGUAGES, write_match, write_player, write_report


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def _size(value):
    if not re.fullmatch(r"[1-9]\d*x[1-9]\d*", value):
        raise ValueError("size must be WIDTHxHEIGHT with positive even dimensions")
    width, height = map(int, value.split("x"))
    if width % 2 or height % 2:
        raise ValueError("size must have even dimensions")
    return width, height


def _parser():
    parser = _Parser(
        prog="pitch-replay", description="Replay rugby and football tracking data"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="replay a scripted rugby or football clip")
    demo.add_argument("--sport", choices=SPORTS, default="rugby")
    demo.add_argument(
        "--offline", action="store_true", help="football: skip the open-data download"
    )
    demo.add_argument("--no-view", action="store_true")
    demo.add_argument("-o", type=Path, default=Path("build/demo"))
    importer = sub.add_parser("import", help="import open football tracking data")
    importer.add_argument("provider", choices=("metrica", "skillcorner"))
    importer.add_argument("--match-id", required=True)
    importer.add_argument("--start", type=float, default=0.0)
    importer.add_argument("--end", type=float, default=60.0)
    importer.add_argument("-o", type=Path, required=True)
    for command in ("view", "stats", "render"):
        p = sub.add_parser(command)
        p.add_argument("folder", type=Path)
        if command == "stats":
            p.add_argument("--events", type=Path, help="CSV of coded rugby events")
        if command in ("view", "render"):
            p.add_argument("--control", action="store_true")
            p.add_argument("--lines", action="store_true")
            p.add_argument("--labels", choices=("id", "speed", "off"), default="id")
            p.add_argument(
                "--no-labels", dest="labels", action="store_const", const="off"
            )
        if command == "render":
            p.add_argument("-o", type=Path, required=True)
            p.add_argument("--size")
            p.add_argument("--side-by-side", action="store_true")
            p.add_argument("--video", type=Path)
            p.add_argument("--start", type=float, default=0.0)
            p.add_argument("--end", type=float)
            p.add_argument("--trails", action="store_true")
            p.add_argument("--shape", action="store_true")
            p.add_argument("--heatmap", choices=("home", "away"))
            p.add_argument("--no-hud", action="store_true")

    web = sub.add_parser("web", help="write a browser player with detections drawn")
    web.add_argument("folders", type=Path, nargs="+", metavar="folder")
    web.add_argument("-o", type=Path, required=True)
    web.add_argument("--video", type=Path, help="source footage, if it moved")
    web.add_argument("--title", help="default: the video's file name")
    web.add_argument("--lang", choices=LANGUAGES, default="en")

    match = sub.add_parser("match", help="analyse a whole match, one fixed camera")
    steps = match.add_subparsers(dest="step", required=True)
    for step, text in (
        ("scan", "record camera poses and detections; slow, resumes, shareable"),
        ("kits", "teach the look of both teams from the scan"),
        ("clips", "build one clip per continuous shot from the scan"),
        ("stats", "team statistics over all clips"),
        ("report", "turn the statistics into a web page"),
    ):
        p = steps.add_parser(step, help=text)
        if step != "report":
            p.add_argument("--setup", type=Path, required=True, help="match setup JSON")
        p.add_argument("-o", type=Path, required=True)
        if step == "stats":
            p.add_argument("folders", type=Path, nargs="+", metavar="clip")
            continue
        if step == "report":
            p.add_argument("stats", type=Path, help="JSON written by match stats")
            p.add_argument("--title", help="default: the score")
            p.add_argument("--intro", help="one sentence under the title")
            p.add_argument("--lang", choices=LANGUAGES, default="en")
            continue
        p.add_argument("video", type=Path)
        if step != "scan":
            p.add_argument("--scan", type=Path, nargs="+", required=True)
        if step == "kits":
            continue
        p.add_argument("--start", type=float, default=0.0)
        p.add_argument("--end", type=float)
        p.add_argument("--jobs", type=int, help="processes; default: one per core")

    for command in ("calibrate", "extract"):
        p = sub.add_parser(command)
        p.add_argument("video", type=Path)
        p.add_argument("-o", type=Path, required=True)
        p.add_argument("--start", type=float, default=0.0)
        p.add_argument("--end", type=float)
        p.add_argument("--sport", choices=SPORTS, help="default: rugby")
        if command == "calibrate":
            p.add_argument("--every", type=float, default=4.0)
            p.add_argument("--pitch-length", type=float, help="goal line to goal line")
            p.add_argument("--pitch-width", type=float)
            p.add_argument("--in-goal", type=float, help="rugby in-goal depth")
        else:
            group = p.add_mutually_exclusive_group(required=True)
            group.add_argument("--calibration", type=Path)
            group.add_argument("--pitch-weights", type=Path)
            p.add_argument(
                "--detector", choices=["rfdetr", "ultralytics"], default="rfdetr"
            )
            p.add_argument("--detector-weights", type=Path)
            p.add_argument("--model-size", default="nano")
            p.add_argument("--resolution", type=int, default=768)
            p.add_argument(
                "--device", choices=["auto", "mps", "cuda", "cpu"], default="auto"
            )
            p.add_argument("--no-cache", action="store_true")
            p.add_argument("--home-attacks", choices=["left", "right"])
    return parser


def _match_command(args):
    from .extract.match import MatchSetup, assemble, learn_kits, scan

    def progress(text):
        print(text, flush=True)

    if args.step == "report":
        stats = json.loads(args.stats.read_text())
        print(f"Open {write_report(stats, args.o, args.title, args.intro, args.lang)}")
        return
    setup = MatchSetup.load(args.setup)
    if args.step == "scan":
        scan(args.video, args.o, setup.scan, args.start, args.end, args.jobs, progress)
    elif args.step == "clips":
        only = args.start, float("inf") if args.end is None else args.end
        assemble(args.video, args.scan, args.o, setup, only, args.jobs, progress)
    elif args.step == "kits":
        learn_kits(args.video, args.scan, setup, args.o, progress=progress)
    else:
        from .match_stats import load_phases, load_visits, match_summary

        result = match_summary(
            args.folders,
            None if setup.events is None else load_events(setup.events),
            None if setup.phases is None else load_phases(setup.phases),
            setup.half_time_s,
            None if setup.visits is None else load_visits(setup.visits),
        )
        args.o.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")


def _requested_pitch(args):
    """The pitch asked for on the command line, or None to keep an existing file's."""
    sizes = {
        "length": args.pitch_length,
        "width": args.pitch_width,
        "in_goal": args.in_goal,
    }
    sizes = {k: v for k, v in sizes.items() if v is not None}
    if args.sport is None and not sizes and args.o.exists():
        return None
    sport = args.sport or "rugby"
    if sport != "rugby" and "in_goal" in sizes:
        raise ValueError("--in-goal applies to rugby only")
    return replace(DEFAULT_PITCHES[sport], **sizes)


def _extract_command(args):
    if not args.video.is_file():
        raise ValueError(f"Unreadable video: {args.video}")
    from .extract import require_extract

    require_extract()
    from .extract.video import VideoReader

    # Read the video first so an invalid source has one clear diagnostic.
    with VideoReader(args.video, args.start, args.end) as reader:
        if args.command == "calibrate":
            from .extract.calibrate_ui import _run_calibrate

            _run_calibrate(reader, args.o, args.every, pitch=_requested_pitch(args))
            return
    fps = reader.info.fps
    from .extract.calibration import load_calibration, KeyframeFlowMapper
    from .extract.auto_pitch import KeypointModelMapper
    from .extract.detect import RFDetrDetector, UltralyticsDetector
    from .extract.pipeline import run_extract, ExtractConfig

    mapper = (
        KeyframeFlowMapper(load_calibration(args.calibration))
        if args.calibration
        else KeypointModelMapper(
            args.pitch_weights,
            args.device,
            pitch=DEFAULT_PITCHES[args.sport or "rugby"],
        )
    )
    if args.calibration and args.sport not in (None, mapper.calibration.sport):
        raise ValueError(
            f"calibration is for {mapper.calibration.sport}, not {args.sport}"
        )
    if isinstance(mapper, KeyframeFlowMapper) and not __import__("math").isclose(
        mapper.calibration.fps, fps, rel_tol=0.001
    ):
        raise ValueError(
            f"calibration fps {mapper.calibration.fps:g} does not match video fps {fps:g}"
        )
    if args.detector == "ultralytics":
        if args.detector_weights is None:
            raise ValueError("--detector-weights required for ultralytics")
        detector = UltralyticsDetector(args.detector_weights, args.device)
    else:
        detector = RFDetrDetector(
            args.model_size, args.resolution, args.device, weights=args.detector_weights
        )
    cfg = ExtractConfig(
        args.start,
        args.end,
        args.device,
        detector,
        mapper,
        home_attacks=args.home_attacks,
    )

    def progress(stage, i, n):
        print(f"{stage}: {i}/{n}", flush=True)

    if args.no_cache:
        import tempfile

        with tempfile.TemporaryDirectory(prefix="pitch-replay-") as temp:
            cfg.cache_dir = Path(temp)
            run_extract(args.video, args.o, cfg, progress)
    else:
        run_extract(args.video, args.o, cfg, progress)


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
        if args.command == "demo":
            if args.sport == "rugby" or args.offline:
                clip = synthetic_clip(sport=args.sport)
            else:
                try:
                    clip = import_open_data("metrica", 1, end_s=10.0)
                except Exception as exc:
                    print(
                        f"Open data unavailable ({' '.join(str(exc).split())}); using synthetic demo",
                        file=sys.stderr,
                    )
                    clip = synthetic_clip()
            save_clip(clip, args.o)
            if not args.no_view:
                run_viewer(clip)
        elif args.command == "import":
            save_clip(
                import_open_data(args.provider, args.match_id, args.start, args.end),
                args.o,
            )
        elif args.command == "match":
            _match_command(args)
        elif args.command in ("calibrate", "extract"):
            _extract_command(args)
        elif args.command == "web":
            clips = [load_clip(folder) for folder in args.folders]
            page = (write_player if len(clips) == 1 else write_match)(
                clips[0] if len(clips) == 1 else clips,
                args.o,
                args.video,
                args.title,
                args.lang,
                lambda stage: print(stage, flush=True),
            )
            print(f"Open {page}")
        else:
            dimensions = (
                _size(args.size or ("3840x1080" if args.side_by_side else "1920x1080"))
                if args.command == "render"
                else None
            )
            clip = load_clip(args.folder)
            if args.command == "view":
                run_viewer(
                    clip,
                    RenderOptions(
                        control=args.control, lines=args.lines, labels=args.labels
                    ),
                )
            elif args.command == "stats":
                result = summary(clip)
                if args.events is not None:
                    if clip.meta.sport != "rugby":
                        raise ValueError("--events applies to rugby clips only")
                    result["events"] = event_summary(clip, load_events(args.events))
                print(json.dumps(result, indent=2, allow_nan=False))
                source = result["attack_directions"]["source"]
                print(
                    "Attack directions: "
                    + (
                        "metadata"
                        if source == "metadata"
                        else "inferred"
                        if source
                        else "unknown"
                    ),
                    file=sys.stderr,
                )
            else:
                opts = RenderOptions(
                    width=dimensions[0],
                    height=dimensions[1],
                    trails=args.trails,
                    shape=args.shape,
                    heatmap=args.heatmap,
                    hud=not args.no_hud,
                    labels=args.labels,
                    control=args.control,
                    lines=args.lines,
                )
                render_video(
                    clip,
                    args.o,
                    opts,
                    args.start,
                    args.end,
                    side_by_side=args.side_by_side,
                    video=args.video,
                )
        return 0
    except (ValueError, OSError, RuntimeError, KloppyError) as exc:
        print(f"pitch-replay: {' '.join(str(exc).split())}", file=sys.stderr)
        return 2
    except SystemExit as exc:
        return int(exc.code or 0)


if __name__ == "__main__":
    sys.exit(main())

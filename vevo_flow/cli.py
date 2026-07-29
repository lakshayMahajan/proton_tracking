"""Command-line entry point.

    python -m vevo_flow.cli analyze STUDY_DIR [-o beats.csv]
    python -m vevo_flow.cli frame  FRAME.png  [--vxml FRAME.vxml] [--plot out.png]
    python -m vevo_flow.cli probe  FRAME.dimg [--vxml FRAME.vxml]
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from typing import List

from .pipeline import analyze_acquisition, analyze_study, AcquisitionResult
from . import raw as raw_mod


def _write_csv(results: List[AcquisitionResult], out_path: str) -> None:
    rows = [r for res in results for r in res.to_rows()]
    if not rows:
        print("no beats extracted", file=sys.stderr)
        return
    fields = list(rows[0].keys())
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} beats from {len(results)} acquisitions -> {out_path}")


def cmd_analyze(args: argparse.Namespace) -> None:
    results = analyze_study(args.study_dir)
    _write_csv(results, args.out)


def cmd_frame(args: argparse.Namespace) -> None:
    res = analyze_acquisition(args.png, vxml_path=args.vxml)
    print(f"acquisition : {res.name}")
    print(f"scaling src : {res.scaling.source}  "
          f"cm/s/px={res.scaling.cm_s_per_px:.4g}  s/px={res.scaling.s_per_px:.4g}  "
          f"cm/px={res.scaling.cm_per_px}")
    print(f"fs          : {res.fs:.1f} columns/s")
    print(f"baseline row: {res.trace.baseline_row}")
    if res.ecg is not None:
        print(f"R-peaks     : {len(res.ecg.r_peaks)}")
    if res.diameter is not None:
        print(f"diameter    : {res.diameter.diameter_cm:.4f} cm "
              f"(valid {res.diameter.valid_fraction:.0%})")
    print(f"beats       : {len(res.beats)}")
    for bf in res.beat_flows:
        b = bf.beat
        print(f"  beat {b.index:2d}  t={b.t_start_s:6.3f}s  "
              f"mean_v={b.mean_v_cm_s:7.2f} cm/s  "
              f"PSV={b.peak_systolic_cm_s:7.2f}  EDV={b.end_diastolic_cm_s:7.2f}  "
              f"Q={bf.flow_ml_min:8.3f} mL/min")
    print(f"weighted mean flow: {res.weighted_mean_flow_ml_min:.3f} mL/min")

    if args.plot:
        from .plotting import plot_summary
        plot_summary(res, args.plot)
        print(f"summary figure -> {args.plot}")


def cmd_probe(args: argparse.Namespace) -> None:
    hint = None
    if args.vxml and os.path.exists(args.vxml):
        from . import vxml as vxml_mod
        s = vxml_mod.parse_scaling(args.vxml)
        # image geometry hint if the vxml exposed it (best-effort)
        hint = None
    pr = raw_mod.probe(args.raw, vxml_hint=hint)
    print(f"file        : {pr.path}")
    print(f"size        : {pr.size_bytes} bytes")
    print(f"header guess: {pr.header_len_guess} bytes")
    print(f"header ascii: {pr.header_ascii[:80]!r}")
    print(f"dtypes tried: {pr.dtypes_tried}")
    if not pr.candidate_geometries:
        print("no self-consistent geometry found — needs a known reference frame")
    for g in pr.candidate_geometries:
        print(f"  candidate: {g.width}x{g.height}  dtype={g.dtype}  "
              f"frames={g.n_frames}  header={g.header_bytes}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="vevo_flow", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze", help="analyze a whole study directory")
    a.add_argument("study_dir")
    a.add_argument("-o", "--out", default="beats.csv")
    a.set_defaults(func=cmd_analyze)

    f = sub.add_parser("frame", help="analyze a single composite PNG")
    f.add_argument("png")
    f.add_argument("--vxml")
    f.add_argument("--plot")
    f.set_defaults(func=cmd_frame)

    r = sub.add_parser("probe", help="probe a raw .bimg/.dimg/.pimg layer")
    r.add_argument("raw")
    r.add_argument("--vxml")
    r.set_defaults(func=cmd_probe)
    return p


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

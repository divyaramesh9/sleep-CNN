"""Command-line entry points for the Part 1 pipeline.

    python -m sleepcnn inventory          # discover + pair + inventory.json
    python -m sleepcnn download [--recordings SC4001 SC4002 ...]
    python -m sleepcnn prepare [--recordings ...] [--force]
    python -m sleepcnn split              # fixed 62/8/8 subject-grouped split
    python -m sleepcnn report             # report.json + report.md + figures
    python -m sleepcnn smoke              # 3-recording end-to-end check
    python -m sleepcnn describe RID       # inspect one prepared recording
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config
from .download import download_recordings
from .inventory import build_inventory, load_inventory, save_inventory
from .prepare import prepare_all
from .report import gather_stats, make_figures, summarize, write_markdown
from .split import build_manifest, check_disjoint, save_manifest

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw" / "sleep-cassette"
META = DATA / "raw" / "meta"
INV_JSON = DATA / "inventory" / "inventory.json"
PROCESSED = DATA / "processed"
AUDITS = DATA / "reports" / "recordings"
SPLIT_JSON = DATA / "splits" / "split_manifest.json"
REPORT_DIR = DATA / "reports"
SMOKE_IDS = ["SC4001", "SC4002", "SC4011"]  # 2 subjects, both nights of subj 0


def _inv(args) -> dict:
    p = Path(args.inventory)
    if not p.exists():
        raise SystemExit(f"{p} missing — run `python -m sleepcnn inventory`")
    return load_inventory(p)


def cmd_inventory(args):
    cfg = load_config(args.config)
    inv = build_inventory(cfg, META)
    out = save_inventory(inv, INV_JSON)
    print(json.dumps({k: inv[k] for k in ("discovered", "discrepancy")},
                     indent=2))
    if inv["issues"]:
        print("issues:", inv["issues"])
    print(f"wrote {out}")


def cmd_download(args):
    cfg = load_config(args.config)
    results = download_recordings(_inv(args), RAW, args.recordings or None)
    bad = {r: v for r, v in results.items()
           if isinstance(v, dict) and v.get("psg", {}).get("status") == "failed"}
    print(f"done: {len(results)} recordings attempted; "
          f"{len(bad)} failures")
    for r, v in bad.items():
        print("FAILED", r, v)


def cmd_prepare(args):
    cfg = load_config(args.config)
    results = prepare_all(_inv(args), RAW, PROCESSED, AUDITS, cfg,
                          recording_ids=args.recordings or None,
                          force=args.force)
    done = sum(1 for s in results.values() if s["status"] == "processed")
    fail = {r: s for r, s in results.items()
            if s["status"] not in ("processed", "skipped_exists")}
    print(f"processed={done} skipped/ok={len(results) - done - len(fail)} "
          f"failed={len(fail)}")
    for r, s in fail.items():
        print("FAILED", r, s.get("error"), s.get("issues"))


def cmd_split(args):
    cfg = load_config(args.config)
    manifest = build_manifest(_inv(args), cfg)
    check_disjoint(manifest)
    out = save_manifest(manifest, SPLIT_JSON)
    for name, part in manifest["splits"].items():
        print(f"{name}: {part['n_subjects']} subjects, "
              f"{part['n_recordings']} recordings")
    print(f"wrote {out}")


def cmd_report(args):
    stats = gather_stats(AUDITS)
    manifest = json.loads(SPLIT_JSON.read_text()) if SPLIT_JSON.exists() else None
    summary = summarize(_inv(args), stats, manifest, PROCESSED)
    (REPORT_DIR / "report.json").parent.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "report.json").write_text(json.dumps(summary, indent=2))
    figs = make_figures(PROCESSED, REPORT_DIR)
    write_markdown(summary, stats, manifest, REPORT_DIR / "report.md", figs)
    print(f"wrote {REPORT_DIR/'report.json'} and {REPORT_DIR/'report.md'}"
          + (f" (+{len(figs)} figures)" if figs else ""))


def cmd_describe(args):
    from .loader import describe, load_recording

    rec = load_recording(PROCESSED / f"{args.recording}.npz")
    print(json.dumps(describe(rec), indent=2))


def cmd_smoke(args):
    """End-to-end smoke test: 2 subjects, both nights of subject 0."""
    cfg = load_config(args.config)
    inv = _inv(args)
    download_recordings(inv, RAW, SMOKE_IDS)
    results = prepare_all(inv, RAW, PROCESSED, AUDITS, cfg,
                          recording_ids=SMOKE_IDS)
    for rid, s in results.items():
        assert s["status"] == "processed", f"{rid} failed: {s}"
    print("smoke OK:", {r: s["n_epochs_retained"] for r, s in results.items()})


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sleepcnn")
    ap.add_argument("--config", default=None,
                    help="path to preprocess_config.yaml")
    ap.add_argument("--inventory", default=str(INV_JSON))
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("inventory", "split", "report", "smoke"):
        sub.add_parser(name)
    p = sub.add_parser("download")
    p.add_argument("--recordings", nargs="*", default=None)
    p = sub.add_parser("prepare")
    p.add_argument("--recordings", nargs="*", default=None)
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("describe")
    p.add_argument("recording")
    args = ap.parse_args(argv)
    {"inventory": cmd_inventory, "download": cmd_download,
     "prepare": cmd_prepare, "split": cmd_split, "report": cmd_report,
     "smoke": cmd_smoke, "describe": cmd_describe}[args.cmd](args)


if __name__ == "__main__":
    main()

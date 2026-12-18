"""Stage, and optionally upload, the Hugging Face model repo and the demo Space (Phase 5).

python scripts/publish_hf.py model --checkpoint best.pt [--metrics M.json] [--upload]
python scripts/publish_hf.py space [--upload]

Without --upload only the staging folder is written (default outputs/hf/<target>), so
it can be checked first. Uploading needs HF_TOKEN in the environment
(`uv run --env-file .env python scripts/publish_hf.py ...`). Both repos are public.
"""

from __future__ import annotations

import argparse
import os
import sys

from dr_grade.hub import stage_model, stage_space, upload

MODEL_REPO = "erdionatola/dr-grade-efficientnet-b0"
SPACE_REPO = "erdionatola/dr-grade"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=["model", "space"])
    parser.add_argument(
        "--checkpoint", help="best.pt to publish (target: model; v2 is phase7/corn_bgoff_s44)"
    )
    parser.add_argument(
        "--metrics",
        default="docs/metrics_test_v2.json",
        help="test metrics.json whose headline goes into config.json (target: model)",
    )
    parser.add_argument("--out-dir", help="staging folder (default outputs/hf/<target>)")
    parser.add_argument("--repo-id", help="override the Hub repo id")
    parser.add_argument("--no-examples", action="store_true", help="space: skip examples")
    parser.add_argument("--upload", action="store_true", help="upload after staging")
    parser.add_argument("--message", default="Update from scripts/publish_hf.py")
    args = parser.parse_args()

    out_dir = args.out_dir or f"outputs/hf/{args.target}"
    if args.target == "model":
        if not args.checkpoint:
            parser.error("--checkpoint is required for target 'model'")
        staged = stage_model(args.checkpoint, out_dir, metrics_json=args.metrics)
        repo_id, repo_type = args.repo_id or MODEL_REPO, "model"
    else:
        staged = stage_space(out_dir, download_examples=not args.no_examples)
        repo_id, repo_type = args.repo_id or SPACE_REPO, "space"
    print(f"staged {args.target} in {staged}:")
    for path in sorted(p for p in staged.rglob("*") if p.is_file()):
        print(f"  {path.relative_to(staged)}  ({path.stat().st_size:,} B)")

    if args.upload:
        token = os.environ.get("HF_TOKEN")
        if not token:
            sys.exit("HF_TOKEN is not set (use: uv run --env-file .env python ...)")
        print("uploaded:", upload(staged, repo_id, repo_type, token, args.message))


if __name__ == "__main__":
    main()

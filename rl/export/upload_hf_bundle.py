"""Upload the verified Elder Seals RL bundle to a private personal Hugging Face repo.

Safety guarantees:
- Uses standard ``HF_TOKEN`` environment variable or Hugging Face CLI cache without
  ever printing secrets or hardcoding private local paths.
- Enforces personal namespace (``<whoami>/elder-seals-rl``) and refuses company
  namespaces.
- Enforces ``private=True`` on repository creation.
"""

from __future__ import annotations

import argparse

from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Upload Elder Seals RL bundle to a private personal HF repo.")
    parser.add_argument("--bundle-dir", required=True, help="Directory containing curated bundle files to upload.")
    parser.add_argument("--repo-name", default="elder-seals-rl", help="Repository short name under personal namespace.")
    parser.add_argument(
        "--commit-message",
        default="Upload Elder Seals 1-hour GH200 RL model, eval, figures, and seed bank",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    bundle_dir = Path(args.bundle_dir)
    if not bundle_dir.is_dir():
        raise FileNotFoundError(f"Bundle directory does not exist: {bundle_dir}")

    from huggingface_hub import HfApi

    api = HfApi()
    who = api.whoami()
    username = str(who.get("name", "")).strip()
    assert username, "Could not resolve Hugging Face username from whoami()"

    repo_id = f"{username}/{args.repo_name}"
    if "/" not in repo_id or repo_id.split("/", 1)[0].lower() != username.lower():
        raise RuntimeError(f"Refusing non-personal namespace: {repo_id}")

    files = sorted(p for p in bundle_dir.rglob("*") if p.is_file())
    total_mb = sum(p.stat().st_size for p in files) / (1024.0 * 1024.0)
    print(f"[HF] target={repo_id} (private=True) files={len(files)} total={total_mb:.2f} MB", flush=True)
    for p in files:
        print(f"  - {p.relative_to(bundle_dir).as_posix()} ({p.stat().st_size:,} B)", flush=True)

    if args.dry_run:
        print("[HF] dry-run complete; nothing uploaded.", flush=True)
        return

    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    info = api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(bundle_dir),
        commit_message=args.commit_message,
    )
    print(f"[HF] Upload complete: {info}", flush=True)


if __name__ == "__main__":
    main()

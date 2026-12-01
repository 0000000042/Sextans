"""Keep the modules shared by the four DFY repositories identical.

Each shared file has one canonical copy; the other repositories carry byte-identical copies so that every
repository still builds on its own. Edit the canonical copy, then run from any of the checkouts:

    python Sextans/tools/sync_shared.py           # copy canonical -> copies
    python Sextans/tools/sync_shared.py --check   # exit 1 if any copy differs (run before a release)

The four repositories are expected side by side (…/Cetus, …/Fornax, …/Sextans, …/UrsaMajor).
"""
import argparse
import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# file: (canonical location, [copies])
SHARED = {
    "dfy_runtime.py": ("Sextans/src", ["Cetus/src", "UrsaMajor/src", "Fornax/app"]),
    "hud_app.py": ("Cetus/src", ["Sextans/src"]),
    "wavecomplexity.py": ("Cetus/src", ["Sextans/src"]),
    "clipdet_app.py": ("UrsaMajor/src", ["Sextans/src"]),
    "thumbnail32.py": ("UrsaMajor/src", ["Sextans/src"]),
    "thumbnail32.npz": ("UrsaMajor/src", ["Sextans/src"]),
    "fit_detection.py": ("Cetus/tools", ["Sextans/tools"]),
    "train_thumbnail.py": ("UrsaMajor/tools", ["Sextans/tools"]),
}

# Shared blocks inside otherwise different files, delimited by "# >>> name" ... "# <<< name" lines.
BLOCKS = {
    "dfy-install-common": ("Cetus/deploy.ps1", ["UrsaMajor/deploy.ps1", "Sextans/deploy.ps1", "Fornax/deploy.ps1"]),
    "dfy-model-store": ("UrsaMajor/deploy.ps1", ["Sextans/deploy.ps1"]),
}


def block(text, name):
    """(start, end) character span of the block's body (between the marker lines), or None."""
    start = text.find(f"# >>> {name}")
    end = text.find(f"# <<< {name}")
    if start < 0 or end < start:
        return None
    return text.index("\n", start) + 1, end


def read_text(path):
    raw = path.read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    return raw[3 if bom else 0:].decode("utf-8").replace("\r\n", "\n"), bom


def sync_blocks(check):
    stale = 0
    for name, (home, copies) in BLOCKS.items():
        source, _ = read_text(ROOT / home)
        span = block(source, name)
        if span is None:
            raise SystemExit(f"{home}: block {name} not found")
        body = source[span[0]:span[1]]
        for target_name in copies:
            target = ROOT / target_name
            text, bom = read_text(target)
            tspan = block(text, name)
            if tspan is None:
                raise SystemExit(f"{target_name}: block {name} not found")
            if text[tspan[0]:tspan[1]] == body:
                continue
            stale += 1
            if check:
                print(f"DIFFERS  {target_name} [{name}] != {home}")
            else:
                text = text[:tspan[0]] + body + text[tspan[1]:]
                target.write_bytes((b"\xef\xbb\xbf" if bom else b"") + text.replace("\n", "\r\n").encode("utf-8"))
                print(f"updated  {target_name} [{name}]  <-  {home}")
    return stale


def normalized(path):
    """File bytes with CRLF folded to LF, so a Windows checkout (core.autocrlf) compares equal."""
    data = path.read_bytes()
    return data if path.suffix in (".npz",) else data.replace(b"\r\n", b"\n")


def digest(path):
    return hashlib.sha256(normalized(path)).hexdigest()[:12]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="only report differences")
    args = parser.parse_args()
    missing = [repo for repo in ("Cetus", "Fornax", "Sextans", "UrsaMajor") if not (ROOT / repo).is_dir()]
    if missing:
        parser.error(f"missing sibling checkouts under {ROOT}: {', '.join(missing)}")
    stale = 0
    for name, (home, copies) in SHARED.items():
        source = ROOT / home / name
        for target_dir in copies:
            target = ROOT / target_dir / name
            if target.exists() and normalized(target) == normalized(source):
                continue
            stale += 1
            if args.check:
                state = digest(target) if target.exists() else "missing"
                print(f"DIFFERS  {target_dir}/{name} ({state}) != {home}/{name} ({digest(source)})")
            else:
                shutil.copy2(source, target)
                print(f"updated  {target_dir}/{name}  <-  {home}/{name}")
    stale += sync_blocks(args.check)
    if not stale:
        print(f"all {sum(len(c) for _, c in SHARED.values())} shared files and "
              f"{sum(len(c) for _, c in BLOCKS.values())} shared blocks match")
    return 1 if args.check and stale else 0


if __name__ == "__main__":
    sys.exit(main())

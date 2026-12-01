"""Assemble a DFY Windows release ZIP from the PyInstaller output and print its SHA-256 for deploy.ps1.

Cetus / UrsaMajor / Sextans: run <repo>\\build_exe.bat, then, with the same Python environment (the licence
files are read from the installed packages):

    python Sextans/tools/package_release.py Cetus          # -> Cetus/dist/Cetus-win64.zip

Fornax: tools/build_desktop.py already lays out dist/Fornax (licences included); this only zips it:

    python Sextans/tools/package_release.py Fornax

Layout as in the v1.1.0 archives: <App>.exe and its runtime folder, LICENSE, THIRD_PARTY_NOTICES.md,
licenses/ (Python and every bundled package) and the per-app files below. Since v1.2.0 the 1.2 GB clipdet
model is not inside the UrsaMajor / Sextans archives: deploy.ps1 downloads it once into
%USERPROFILE%\\DFY\\shared\\clipdet-v1 and hard-links it into each app.
"""
import argparse
import hashlib
import importlib.metadata
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COMMON = ["numpy", "onnxruntime-directml", "pillow", "pyinstaller", "packaging", "flatbuffers", "protobuf"]
APPS = {
    # repo: (files copied from the repository: source -> path in the archive, licensed packages)
    "Cetus": ({"LICENSE": "LICENSE", "THIRD_PARTY_NOTICES.md": "THIRD_PARTY_NOTICES.md",
               "label_map.json": "label_map.json", "models/yolo11s.onnx": "yolo11s.onnx"}, COMMON + ["PyWavelets"]),
    "UrsaMajor": ({"LICENSE": "LICENSE", "THIRD_PARTY_NOTICES.md": "THIRD_PARTY_NOTICES.md",
                   "docs/说明.txt": "说明.txt"}, COMMON),
    "Sextans": ({"LICENSE": "LICENSE", "THIRD_PARTY_NOTICES.md": "THIRD_PARTY_NOTICES.md",
                 "label_map.json": "label_map.json", "说明.txt": "说明.txt", "src/icon.ico": "icon.ico",
                 "models/yolo11s.onnx": "models/yolo11s.onnx"}, COMMON + ["PyWavelets"]),
}


def licence_files(package):
    """(archive path, source) for a distribution's licence and notice files."""
    dist = importlib.metadata.distribution(package)
    name = dist.metadata["Name"]
    for file in dist.files or []:
        if file.suffix == ".py":
            continue
        if "licenses" in file.parts or "licenses_bundled" in file.parts or file.name.lower().startswith(
                ("license", "copying", "thirdpartynotices", "notice.")):
            source = Path(dist.locate_file(file))
            if source.is_file():
                yield f"licenses/{name}/{file.as_posix()}", source


def collect(repo):
    """{archive path: source file} for one app."""
    bundle = ROOT / repo / "dist" / repo
    if not (bundle / f"{repo}.exe").is_file():
        raise SystemExit(f"{bundle / (repo + '.exe')} not found: build first")
    if repo == "Fornax":
        return {p.relative_to(bundle).as_posix(): p for p in bundle.rglob("*") if p.is_file()}
    extras, packages = APPS[repo]
    runtime = [d for d in bundle.iterdir() if d.is_dir() and (d.name == "_internal" or d.name.startswith("_runtime-"))]
    if len(runtime) != 1:
        raise SystemExit(f"expected one runtime folder in {bundle}, found {[d.name for d in runtime]}")
    files = {f"{repo}.exe": bundle / f"{repo}.exe"}
    files.update({p.relative_to(bundle).as_posix(): p for p in runtime[0].rglob("*") if p.is_file()})
    for source, target in extras.items():
        path = ROOT / repo / source
        if not path.is_file():
            raise SystemExit(f"missing {path}")
        files[target] = path
    files["licenses/Python.txt"] = Path(sys.base_prefix) / "LICENSE.txt"
    for package in packages:
        files.update(licence_files(package))
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("repo", choices=[*APPS, "Fornax"])
    args = parser.parse_args()
    files = collect(args.repo)
    leaked = [name for name in files if name.startswith("模型/") or name.endswith(".bin")]
    if leaked:
        raise SystemExit(f"model files must not be packaged: {leaked[:3]}")
    out = ROOT / args.repo / "dist" / f"{args.repo}-win64.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name in sorted(files, key=lambda n: (n == f"{args.repo}.exe", n)):   # launcher last
            archive.write(files[name], name)
    digest = hashlib.sha256(out.read_bytes()).hexdigest().upper()
    print(f"{out}\n  {len(files)} files, {out.stat().st_size / 2 ** 20:.1f} MiB\n  SHA-256 {digest}")


if __name__ == "__main__":
    main()

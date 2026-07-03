"""Install MFFNet into an Ultralytics source tree.

Usage:
    python MFFNet/install.py --ultralytics /path/to/project/ultralytics
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def backup(path: Path) -> None:
    bak = path.with_suffix(path.suffix + ".mffnet.bak")
    if not bak.exists():
        shutil.copy2(path, bak)


def replace_once(text: str, old: str, new: str, path: Path) -> str:
    if new in text:
        return text
    if old not in text:
        raise RuntimeError(f"Could not patch {path}: missing anchor:\n{old}")
    return text.replace(old, new, 1)


def patch_file(path: Path, replacements: list[tuple[str, str]]) -> None:
    backup(path)
    text = path.read_text(encoding="utf-8")
    for old, new in replacements:
        text = replace_once(text, old, new, path)
    path.write_text(text, encoding="utf-8")


def ensure_line_after(path: Path, anchor_prefix: str, line: str) -> None:
    backup(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    if line in lines:
        return
    for idx, existing in enumerate(lines):
        if existing.startswith(anchor_prefix):
            lines.insert(idx + 1, line)
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return
    raise RuntimeError(f"Could not patch {path}: missing line prefix {anchor_prefix!r}")


def ensure_after(path: Path, anchor: str, snippet: str) -> None:
    backup(path)
    text = path.read_text(encoding="utf-8")
    if snippet in text:
        return
    if anchor not in text:
        raise RuntimeError(f"Could not patch {path}: missing anchor:\n{anchor}")
    text = text.replace(anchor, anchor + snippet, 1)
    path.write_text(text, encoding="utf-8")


def install(ultralytics_dir: Path) -> None:
    ultralytics_dir = ultralytics_dir.resolve()
    if ultralytics_dir.name != "ultralytics":
        raise SystemExit("--ultralytics must point to the ultralytics package directory")
    if not (ultralytics_dir / "nn" / "tasks.py").exists():
        raise SystemExit(f"Could not find nn/tasks.py under {ultralytics_dir}")

    modules_dir = ultralytics_dir / "nn" / "modules"
    cfg_dir = ultralytics_dir / "cfg" / "models" / "mm"
    cfg_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(ROOT / "mffnet_modules.py", modules_dir / "mffnet.py")
    shutil.copy2(ROOT / "MFFNet.yaml", cfg_dir / "MFFNet.yaml")

    modules_init = modules_dir / "__init__.py"
    ensure_line_after(modules_init, "from .fscf import ", "from .mffnet import LSFD, MFAB, MDCB")
    for name in ("LSFD", "MFAB", "MDCB"):
        ensure_after(modules_init, '    "MRCB",\n', f'    "{name}",\n')

    tasks = ultralytics_dir / "nn" / "tasks.py"
    for name in ("LSFD", "MFAB", "MDCB"):
        ensure_after(tasks, "    MRCB,\n", f"    {name},\n")
    for name in ("LSFD", "MDCB"):
        ensure_after(tasks, "            MRCB,\n", f"            {name},\n")
    ensure_after(
        tasks,
        "        C3k2_RetBlock, C3k2_Heat, C3k2_WTConv, C3k2_FMB,\n",
        "        MFAB,\n",
    )
    text = tasks.read_text(encoding="utf-8")
    if "elif m in {DRFD, LSFD}:" not in text:
        text = replace_once(text, "        elif m is DRFD:\n", "        elif m in {DRFD, LSFD}:\n", tasks)
        tasks.write_text(text, encoding="utf-8")

    print(f"Installed MFFNet into {ultralytics_dir}")
    print(f"Model YAML: {cfg_dir / 'MFFNet.yaml'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ultralytics", required=True, type=Path, help="Path to the ultralytics package directory")
    args = parser.parse_args()
    install(args.ultralytics)


if __name__ == "__main__":
    main()

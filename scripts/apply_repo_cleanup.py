# -*- coding: utf-8 -*-
r"""按《仓库清理方案》执行"移出 git"：把已否决/失败增强实验的实操结果与中间产物
移动到本地归档 `_archive\artifacts_20261213\<原路径>`（不删除、可随时取回）。

范围（2026-12-13 用户确认）：**只动增强部分**；识别/分割相关（`seg_eval/`、`seg_ref*/`、
`seg_map*.json`）保留不动，留待识别会话处理。

用法：
  python scripts\apply_repo_cleanup.py            # dry-run，只打印
  python scripts\apply_repo_cleanup.py --apply    # 真正移动文件
"""
from __future__ import annotations

import argparse
import collections
import os
import shutil
import subprocess

ROOT = r"C:\Users\12983\Documents\repro"
GIT = os.path.join(ROOT, "PortableGit", "cmd", "git.exe")
ARCHIVE = os.path.join(ROOT, "_archive", "artifacts_20261213")

KEEP_PHONE = {
    "demo_phone/case1/mf5_8bit.png", "demo_phone/case1/single_8bit.png",
    "demo_phone/case1/variants/mf_base.png", "demo_phone/case1/variants/mf_final.png",
    "demo_phone/case1/variants/single_base.png", "demo_phone/case1/variants/single_final.png",
    "demo_phone/case2/mf8_8bit.png", "demo_phone/case2/single_8bit.png",
}
KEEP_PHONE_PREFIX = (
    "demo_phone/case2/variants/",      # 当前主结果变体
    "demo_phone/case2/seg_map",        # 识别侧结果，保留
    "demo_phone/seg_ref",              # 识别侧伪 GT，保留
    "demo_phone/seg_eval/",            # 识别侧评估，保留
)
KEEP_FVB_PREFIX = ("demo_final_vs_base/FOUR/", "demo_final_vs_base/FINAL_PNG/", "demo_final_vs_base/input/")
MOVE_TOP = ("demo_denoise_try/", "demo_official/", "demo_A/")
GITIGNORE_ADD = """
# ===== 2026-12-13 仓库清理：已否决/失败增强实验的实操结果移出仓库（本地归档 _archive/artifacts_20261213/）=====
demo_phone/frames/
demo_phone/user_dark_q*/
demo_phone/preview/
demo_denoise_try/
demo_official/
demo_A/
demo_mosaic/
demo_final_vs_base/
demo_audit/
"""


def git(*args: str) -> str:
    return subprocess.run([GIT, "-C", ROOT, *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace").stdout


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="真正移动文件（默认只 dry-run）")
    args = ap.parse_args()

    files = [l.strip() for l in git("ls-files").splitlines() if l.strip()]
    md_text = "".join(
        open(os.path.join(ROOT, f.replace("/", os.sep)), encoding="utf-8", errors="ignore").read()
        for f in files if f.lower().endswith(".md") and os.path.isfile(os.path.join(ROOT, f.replace("/", os.sep)))
    )

    rows: list[tuple[str, float, str]] = []

    def add(f: str, reason: str) -> None:
        p = os.path.join(ROOT, f.replace("/", os.sep))
        mb = os.path.getsize(p) / 1024 / 1024 if os.path.isfile(p) else 0.0
        rows.append((f, mb, reason))

    for f in files:
        if f.startswith("demo_phone/"):
            if f in KEEP_PHONE or f.startswith(KEEP_PHONE_PREFIX) or f.lower().endswith((".json", ".csv")):
                continue
            add(f, "phone 增强实验：16-bit/原始帧/DNG/重复副本")
        elif f.startswith("demo_mosaic/"):
            if f.lower().endswith((".csv", ".json")) or os.path.basename(f) in md_text:
                continue
            add(f, "mosaic 已否决实验（E5/E8/v4/region/dither/conservative…）")
        elif f.startswith("demo_final_vs_base/"):
            if f.startswith(KEEP_FVB_PREFIX) or f.lower().endswith((".csv", ".json")):
                continue
            add(f, "final_vs_base 中间轮次结果")
        elif f.startswith("demo_audit/"):
            if f.lower().endswith((".csv", ".json")) or os.path.basename(f) in md_text:
                continue
            add(f, "audit 过程图")
        elif f.startswith(MOVE_TOP):
            add(f, "整目录移出（早期失败方案，0 引用）")

    total = sum(mb for _, mb, _ in rows)
    print(f"{'APPLY' if args.apply else 'DRY-RUN'}：{len(rows)} 个文件 / {total / 1024:.2f} GB")
    agg: dict[str, list] = collections.defaultdict(lambda: [0, 0.0])
    for f, mb, _ in rows:
        agg[f.split("/")[0]][0] += 1
        agg[f.split("/")[0]][1] += mb
    for k, (n, s) in sorted(agg.items(), key=lambda kv: -kv[1][1]):
        print(f"  {s / 1024:7.2f} GB  {n:5d} 个  {k}")

    if not args.apply:
        print("\n(dry-run 未移动任何文件；加 --apply 执行)")
        return 0

    for f, _, _ in rows:
        src = os.path.join(ROOT, f.replace("/", os.sep))
        dst = os.path.join(ARCHIVE, f.replace("/", os.sep))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.move(src, dst)
    print(f"[ok] 已移动到 {ARCHIVE}")

    gi = os.path.join(ROOT, ".gitignore")
    txt = open(gi, encoding="utf-8").read() if os.path.isfile(gi) else ""
    if "artifacts_20261213" not in txt:
        open(gi, "a", encoding="utf-8", newline="\n").write(GITIGNORE_ADD)
        print("[ok] .gitignore 已增补")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

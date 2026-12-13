# -*- coding: utf-8 -*-
"""清理方案 dry-run：列出"建议移出 git"的文件清单，不移动、不删除任何东西。

规则见 docs/仓库清理方案_20261213.md。
输出：docs/仓库清理_文件清单.csv（path, MB, reason）
用法：python scripts\plan_repo_cleanup.py
"""
from __future__ import annotations

import collections
import csv
import os
import subprocess

ROOT = r"C:\Users\12983\Documents\repro"
GIT = os.path.join(ROOT, "PortableGit", "cmd", "git.exe")
OUT_CSV = os.path.join(ROOT, "docs", "仓库清理_文件清单.csv")

KEEP_PHONE = {
    "demo_phone/case1/mf5_8bit.png", "demo_phone/case1/single_8bit.png",
    "demo_phone/case1/variants/mf_base.png", "demo_phone/case1/variants/mf_final.png",
    "demo_phone/case1/variants/single_base.png", "demo_phone/case1/variants/single_final.png",
    "demo_phone/case2/mf8_8bit.png", "demo_phone/case2/single_8bit.png",
    "demo_phone/case2/variants/mf8_base.png", "demo_phone/case2/variants/mf8_final.png",
    "demo_phone/case2/variants/mf4_base.png", "demo_phone/case2/variants/mf4_final.png",
    "demo_phone/case2/variants/single_base.png", "demo_phone/case2/variants/single_final.png",
}
KEEP_PHONE_PREFIX = ("demo_phone/case2/seg_map", "demo_phone/seg_ref_case2/")
KEEP_FVB_PREFIX = ("demo_final_vs_base/FOUR/", "demo_final_vs_base/FINAL_PNG/", "demo_final_vs_base/input/")
MOVE_TOP = ("demo_denoise_try/", "demo_official/", "demo_A/")


def git(*args: str) -> str:
    return subprocess.run([GIT, "-C", ROOT, *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace").stdout


def main() -> int:
    files = [l.strip() for l in git("ls-files").splitlines() if l.strip()]
    md_text = "".join(
        open(os.path.join(ROOT, f.replace("/", os.sep)), encoding="utf-8", errors="ignore").read()
        for f in files if f.lower().endswith(".md") and os.path.isfile(os.path.join(ROOT, f.replace("/", os.sep)))
    )

    rows: list[tuple[str, float, str]] = []

    def add(f: str, reason: str) -> None:
        p = os.path.join(ROOT, f.replace("/", os.sep))
        mb = os.path.getsize(p) / 1024 / 1024 if os.path.isfile(p) else 0.0
        rows.append((f, round(mb, 3), reason))

    for f in files:
        if f.startswith("demo_phone/"):
            if f in KEEP_PHONE or f.startswith(KEEP_PHONE_PREFIX):
                continue
            add(f, "phone: 失败方案/16-bit/副本/原始帧/DNG")
        elif f.startswith("demo_mosaic/"):
            if f.lower().endswith((".csv", ".json")) or os.path.basename(f) in md_text:
                continue
            add(f, "mosaic: 未引用/已否决实验")
        elif f.startswith("demo_final_vs_base/"):
            if f.startswith(KEEP_FVB_PREFIX) or f.lower().endswith((".csv", ".json")):
                continue
            add(f, "final_vs_base: 中间轮次结果")
        elif f.startswith("demo_audit/"):
            if f.lower().endswith((".csv", ".json")) or os.path.basename(f) in md_text:
                continue
            add(f, "audit: 过程图")
        elif f.startswith(MOVE_TOP):
            add(f, "整目录移出（0 引用/失败方案）")

    total = sum(r[1] for r in rows)
    moved = {r[0] for r in rows}
    kept = [(f, os.path.getsize(os.path.join(ROOT, f.replace("/", os.sep))) / 1024 / 1024)
            for f in files
            if f not in moved and os.path.isfile(os.path.join(ROOT, f.replace("/", os.sep)))]

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "MB", "reason"])
        w.writerows(rows)

    print(f"dry-run：建议移出 {len(rows)} 个文件，合计 {total / 1024:.2f} GB")
    agg: dict[str, list] = collections.defaultdict(lambda: [0, 0.0])
    for f, mb, _ in rows:
        agg[f.split("/")[0]][0] += 1
        agg[f.split("/")[0]][1] += mb
    for k, (n, s) in sorted(agg.items(), key=lambda kv: -kv[1][1]):
        print(f"  {s / 1024:7.2f} GB  {n:5d} 个  {k}")
    print(f"\n保留 {len(kept)} 个文件，合计 {sum(s for _, s in kept):.0f} MB")
    print("清单:", OUT_CSV)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

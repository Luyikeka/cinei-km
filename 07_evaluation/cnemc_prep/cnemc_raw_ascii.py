#!/usr/bin/env python
"""
CNEMC raw tree: ASCII-named symlinks to every Chinese-named folder and file
==========================================================================
Creates <out>/<ascii name> -> <raw>/<original path> for the fixed table
below and writes <out>/MAPPING.tsv (ascii, chinese, pinyin, target). Scripts
read the raw data through <out>, so no Chinese path ever appears in a command
line. The ASCII-named yearly folders are linked as well, so <out> is a
complete root for find/os.walk (with followlinks).

    python -P voc/src/cnemc_raw_ascii.py --raw ${CINEI_WORK}/obs/cnemc/raw \
      --out ${CINEI_WORK}/obs/cnemc/processed/raw_ascii

Never writes under --raw. An existing link pointing elsewhere is a failure,
not overwritten; a missing target is a failure.
"""
import argparse
import os
import sys

from pypinyin import lazy_pinyin

# ascii name -> path relative to raw. Chinese components get a pinyin column.
LINKS = [
    ("Sites_20140513-20141231", "Sites_20140513-20141231"),
    ("Sites_20150101-20151231", "Sites_20150101-20151231"),
    ("Sites_20160101-20161231", "Sites_20160101-20161231"),
    ("Sites_20170101-20171231", "Sites_20170101-20171231"),
    ("Sites_20180101-20181231", "Sites_20180101-20181231"),
    ("Sites_20190101-20191231", "Sites_20190101-20191231"),
    ("Sites_20200101-20201231", "Sites_20200101-20201231"),
    ("Sites_20210101-20211231", "站点_20210101-20211231"),
    ("Sites_20210101-20211231.zip", "站点_20210101-20211231.zip"),
    # 2022: the CSVs sit one level down, in a folder whose name is 站点 written
    # in UTF-8 and displayed as CP437 (mojibake); the link points at that inner folder
    ("Sites_20220101-20221231", "Sites_20220101-20221231/τ½Öτé╣_20220101-20221231"),
    ("Sites_20230101-20231231", "Sites_20230101-20231231"),
    ("station_list_2020-12-06.xlsx", "站点列表-2020.12.06起.xlsx"),
    ("station_list_2025-02-25.xlsx", "站点列表-2025.02.25起.xlsx"),
    ("station_lists_2021-01-01_bulk_download.zip", "【批量下载】站点列表-2021.01.01起等.zip"),
    ("station_lists_public", "station_lists/公开"),
    ("station_lists_public_national_air_quality", "station_lists/公开/全国空气质量"),
    ("station_lists_public_national_air_quality_station_list",
     "station_lists/公开/全国空气质量/_站点列表"),
    ("station_list_2021-01-01.csv", "station_lists/公开/全国空气质量/_站点列表/站点列表-2021.01.01起.csv"),
    ("station_list_2021-01-01.xlsx", "station_lists/公开/全国空气质量/_站点列表/站点列表-2021.01.01起.xlsx"),
]


def has_cjk(s):
    return any("　" <= ch <= "鿿" or "＀" <= ch <= "￯" for ch in s)


def pinyin_of(path):
    """Tone-less pinyin of the last path component, '' if it has no Chinese;
    the mojibake 2022 folder is named, not transliterated."""
    base = path.rsplit("/", 1)[-1]
    if "τ½Öτé╣" in base:
        return "zhandian (UTF-8 shown as CP437)" + base.split("τ½Öτé╣", 1)[1]
    if not has_cjk(base):
        return ""
    return "".join(lazy_pinyin(base)).replace("【", "[").replace("】", "]")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    raw, out = os.path.abspath(a.raw), os.path.abspath(a.out)
    if out == raw or out.startswith(raw + os.sep):
        raise SystemExit("FAIL: --out must not be under --raw")
    os.makedirs(out, exist_ok=True)
    rows, rc = [], 0
    for name, rel in LINKS:
        target = os.path.join(raw, rel)
        link = os.path.join(out, name)
        if not os.path.exists(target):
            print(f"FAIL: missing target {target}")
            rc = 1
            continue
        if os.path.islink(link):
            if os.readlink(link) != target:
                print(f"FAIL: {link} exists and points to {os.readlink(link)}, not {target}")
                rc = 1
                continue
            state = "kept"
        elif os.path.exists(link):
            print(f"FAIL: {link} exists and is not a symlink")
            rc = 1
            continue
        else:
            os.symlink(target, link)
            state = "created"
        rows.append((name, rel if has_cjk(rel) or "τ½Ö" in rel else "", pinyin_of(rel), target))
        print(f"{state:7s} {name} -> {rel}")
    with open(os.path.join(out, "MAPPING.tsv"), "w") as f:
        f.write("ascii\tchinese\tpinyin\ttarget\n")
        for r in rows:
            f.write("\t".join(r) + "\n")
    return rc


if __name__ == "__main__":
    sys.exit(main())

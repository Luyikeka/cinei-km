#!/usr/bin/env python
"""
CNEMC station lists: version difference, pinyin table, polyphone review list
===========================================================================
1. Difference between the previous list (2020-12-06, xlsx) and the current one
   (2021-01-01, csv): codes added and removed, duplicate codes, coordinate
   changes above --coord-tol degrees, name, city and control-flag changes.
2. <out-csv>: every column of the current list plus name_pinyin and
   city_pinyin. pypinyin, tone-less (NORMAL style, u-umlaut written v), each
   run of Chinese characters joined and capitalised, an apostrophe before a
   non-initial syllable starting with a, o or e (Lu'an), other characters kept
   after NFKC (full-width brackets become ASCII). City names in CITY_OVERRIDE
   are taken from the table, never from pypinyin; the JSON lists which
   overrides changed pypinyin's answer.
3. <review-csv>: every station whose name contains a character of
   COMMON_POLYPHONES that pypinyin also lists with more than one tone-less
   reading, with the reading used and the alternatives, for a human check.

    python -P voc/src/cnemc_station_list.py \
      --previous <raw_ascii>/station_list_2020-12-06.xlsx \
      --current <raw_ascii>/station_list_2021-01-01.csv \
      --out-csv <processed>/station_list_2021-01-01_pinyin.csv \
      --review-csv <processed>/station_list_2021-01-01_polyphone_review.csv \
      --json voc/gates/cnemc/station_list_diff.json
"""
import argparse
import json
import re
import sys
import unicodedata

import numpy as np
import pandas as pd
import pypinyin
from pypinyin import Style, lazy_pinyin, pinyin

COLS = ["监测点编码", "监测点名称", "城市", "经度", "纬度", "对照点"]
SHORT = ["code", "name", "city", "lon", "lat", "control"]
CJK = re.compile(r"[一-鿿]+|[^一-鿿]+")
# city -> syllables. The cities the user named (2026-10-27), plus every city
# where pypinyin's phrase dictionary was found wrong on the 2021 list.
CITY_OVERRIDE = {
    "重庆": "chong qing", "长沙": "chang sha", "长春": "chang chun", "厦门": "xia men",
    "蚌埠": "beng bu", "六安": "lu an", "乐山": "le shan", "丽水": "li shui",
    "长治": "chang zhi", "漯河": "luo he", "昌都": "chang du", "朝阳": "chao yang",
    "阿勒泰地区": "a le tai di qu", "锡林郭勒盟": "xi lin guo le meng",
    "克孜勒苏柯尔克孜自治州": "ke zi le su ke er ke zi zi zhi zhou",
    "东莞": "dong guan", "台州": "tai zhou", "七台河": "qi tai he", "六盘水": "liu pan shui",
    "济南": "ji nan", "济宁": "ji ning", "句容": "ju rong", "莆田": "pu tian",
}
# common polyphones (characters whose reading depends on the word); a
# character is flagged only if pypinyin also gives it two tone-less readings.
# Characters polyphonic only through rare or literary readings (南 na, 区 ou,
# 地 de, 家 gu, 大 dai, 石 dan, 台 yi, 号 xiao, 校 jiao, 会 kuai) are left out:
# in a place or station name they are always nan, qu, di, jia, da, shi, tai,
# hao, xiao, hui, and including them flags 700 of 2,024 names.
COMMON_POLYPHONES = set(
    "长重行乐厦朝都藏曲调角便传降解觉卡落率单盛柏华洞番莞堡埔涌济六蚌丽尉宿召沈种查"
    "曾朴繁横弹冲差场称处当读发干更供冠好划几假间将教结尽劲据卷空量露绿埋没模难宁泊"
    "铺期奇强切亲任塞散色扇少省识属数说提挑吐为相血压应载扎占正只转着钻作参还和给系"
    "看佛漯")


def join(syl):
    out = ""
    for i, s in enumerate(syl):
        if i and s[:1] in "aoe":
            out += "'"
        out += s
    return out


def to_pinyin(text, override=None):
    if not isinstance(text, str):
        return ""
    if override and text in override:
        return join(override[text].split()).capitalize()
    text = unicodedata.normalize("NFKC", text)
    return "".join(join(lazy_pinyin(p)).capitalize() if "一" <= p[0] <= "鿿" else p
                   for p in CJK.findall(text))


def readings(ch):
    return sorted(set(pinyin(ch, style=Style.NORMAL, heteronym=True)[0]))


def read_list(path):
    if path.endswith(".csv"):
        d = pd.read_csv(path, dtype=str, encoding="utf-8")
    else:
        d = pd.read_excel(path, dtype=str)
    if list(d.columns[:6]) != COLS:
        raise SystemExit(f"FAIL: {path}: columns {list(d.columns)}")
    return d


def tidy(d):
    t = d.iloc[:, :6].copy()
    t.columns = SHORT
    t["lon"] = pd.to_numeric(t["lon"], errors="coerce")
    t["lat"] = pd.to_numeric(t["lat"], errors="coerce")
    return t


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--previous", required=True)
    ap.add_argument("--current", required=True)
    ap.add_argument("--coord-tol", type=float, default=0.01)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--review-csv", required=True)
    ap.add_argument("--json", required=True)
    a = ap.parse_args(argv)

    cur_raw = read_list(a.current)
    prev, cur = tidy(read_list(a.previous)), tidy(cur_raw)
    rep = {"previous": a.previous, "current": a.current, "pypinyin": pypinyin.__version__,
           "rows": {"previous": len(prev), "current": len(cur)}}
    for nm, d in (("previous", prev), ("current", cur)):
        dup = d[d["code"].duplicated(keep=False)]
        rep[f"duplicates_{nm}"] = {c: int(len(g)) for c, g in dup.groupby("code")}
        rep[f"duplicates_{nm}_identical"] = bool(all(len(g.drop_duplicates()) == 1
                                                     for _, g in dup.groupby("code")))
        rep[f"missing_coords_{nm}"] = sorted(d.loc[d["lon"].isna() | d["lat"].isna(), "code"])
    p1, c1 = prev.drop_duplicates("code").set_index("code"), cur.drop_duplicates("code").set_index("code")
    rep["added"] = sorted(set(c1.index) - set(p1.index))
    rep["removed"] = sorted(set(p1.index) - set(c1.index))
    both = sorted(set(c1.index) & set(p1.index))
    P, C = p1.loc[both], c1.loc[both]
    dlon, dlat = (C["lon"] - P["lon"]).abs(), (C["lat"] - P["lat"]).abs()
    moved = (dlon > a.coord_tol) | (dlat > a.coord_tol)
    rep["coord_change_gt_tol"] = {
        "tol_deg": a.coord_tol, "count": int(moved.sum()),
        "max_deg": float(np.nanmax(np.maximum(dlon, dlat))),
        "stations": [{"code": k, "name_prev": P.at[k, "name"], "name_cur": C.at[k, "name"],
                      "prev": [float(P.at[k, "lon"]), float(P.at[k, "lat"])],
                      "cur": [float(C.at[k, "lon"]), float(C.at[k, "lat"])],
                      "dlon": float(dlon[k]), "dlat": float(dlat[k])} for k in moved[moved].index]}
    rep["coords_filled_in_current"] = sorted(k for k in both
                                             if (P.at[k, "lon"] != P.at[k, "lon"]) and C.at[k, "lon"] == C.at[k, "lon"])
    for col in ("name", "city", "control"):
        ch = P[col].fillna("") != C[col].fillna("")
        rep[f"{col}_changed"] = int(ch.sum())
    rep["control_changed_codes"] = sorted(k for k in both
                                          if (P.at[k, "control"] or "") != (C.at[k, "control"] or ""))

    # pinyin table
    out = cur_raw.copy()
    out["name_pinyin"] = [to_pinyin(x) for x in cur_raw["监测点名称"]]
    out["city_pinyin"] = [to_pinyin(x, CITY_OVERRIDE) for x in cur_raw["城市"]]
    out.to_csv(a.out_csv, index=False, encoding="utf-8")
    rep["city_overrides_changing_pypinyin"] = {
        c: {"pypinyin": to_pinyin(c), "override": to_pinyin(c, CITY_OVERRIDE)}
        for c in sorted(CITY_OVERRIDE) if to_pinyin(c) != to_pinyin(c, CITY_OVERRIDE)}
    rep["city_overrides_not_in_list"] = sorted(set(CITY_OVERRIDE) - set(cur_raw["城市"]))
    non_ascii = [s for s in list(out["name_pinyin"]) + list(out["city_pinyin"]) if not s.isascii()]
    rep["pinyin_non_ascii"] = non_ascii[:20]

    # polyphone review list
    rows, flagged = [], set()
    for _, r in cur_raw.iterrows():
        name = r["监测点名称"]
        if not isinstance(name, str):
            continue
        hits = {ch: readings(ch) for ch in dict.fromkeys(name)
                if ch in COMMON_POLYPHONES and len(readings(ch)) > 1}
        if not hits:
            continue
        # the reading to_pinyin used: per run of Chinese characters, in context
        used = {}
        for run in CJK.findall(unicodedata.normalize("NFKC", name)):
            if "一" <= run[0] <= "鿿":
                for ch, s in zip(run, lazy_pinyin(run)):
                    used.setdefault(ch, s)
        flagged |= set(hits)
        rows.append({"code": r["监测点编码"], "name": name, "city": r["城市"],
                     "name_pinyin": to_pinyin(name),
                     "polyphones": "; ".join(f"{ch} used {used.get(ch, '?')} of {'/'.join(v)}"
                                             for ch, v in hits.items())})
    pd.DataFrame(rows).to_csv(a.review_csv, index=False, encoding="utf-8")
    rep["polyphone_review"] = {"stations": len(rows), "file": a.review_csv,
                               "characters_flagged": "".join(sorted(flagged))}
    with open(a.json, "w") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False, allow_nan=False)
    json.load(open(a.json))
    print(json.dumps({k: (v if not isinstance(v, (list, dict)) or len(json.dumps(v)) < 400
                          else f"<{len(v)} items>") for k, v in rep.items()},
                     indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

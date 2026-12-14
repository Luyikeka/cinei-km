#!/usr/bin/env python
"""Pre-submission validator for an ART chemtracer XML.

ART's checks on this file run after six initialisation stages, so a trivial
XML mistake costs a whole job. This reproduces the ones that are cheap to
check offline:

  1. Every child of <tracers> is a <chemtracer> element, AND there is no
     comment node inside <tracers>. art_check_tracer_children_xml compares
     tixiGetNumberOfChilds with tixiGetNamedChildrenCount(...,'chemtracer')
     under /tracers (mo_art_read_xml.f90:166-181); TiXI counts a comment as
     a child, so one comment inside the element aborts every rank with
     "There are elements that are not called chemtracer in tracers.xml".
     Put comments before <tracers>. This cost job 27882705 on 2026-10-04.
  2. Every chemtracer has an id, and the ids are unique.
  3. Every tracer carries transport, unit and c_solve.
  4. <lifetime> is mandatory for c_solve = OH and c_solve = lt; ART finishes
     with "Lifetime missing for <tracer>" without it.
  5. A tracer with init_mode = 1 carries init_name, which is the variable
     ART looks for in the chem-init file.
  6. No tracer id is a prefix of another id. ICON matches a latbc variable
     by the tracer's own lowercased name (mo_async_latbc.f90:934), so two
     tracers whose names share a prefix, or a boundary file carrying both
     TRX and TRX_mmr, get the two SUMMED into one tracer.

Exit 0 on PASS, 2 on FAIL.
"""
from __future__ import annotations

import argparse
import sys
import xml.dom.minidom as minidom

NEED = ("transport", "unit", "c_solve")
NEED_LIFETIME = ("OH", "lt")


def text_of(el, tag):
    hits = [n for n in el.childNodes
            if n.nodeType == n.ELEMENT_NODE and n.nodeName == tag]
    if not hits:
        return None
    return "".join(c.data for c in hits[0].childNodes
                   if c.nodeType == c.TEXT_NODE).strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("xml", nargs="+")
    args = ap.parse_args()

    bad_total = 0
    for path in args.xml:
        problems = []
        try:
            doc = minidom.parse(path)
        except Exception as exc:                       # noqa: BLE001
            print(f"{path}: NOT WELL FORMED: {exc}")
            bad_total += 1
            continue
        roots = doc.getElementsByTagName("tracers")
        if len(roots) != 1:
            problems.append(f"expected exactly one <tracers> element, found {len(roots)}")
            roots = roots[:1]
        ids = []
        for root in roots:
            comments = [n for n in root.childNodes if n.nodeType == n.COMMENT_NODE]
            if comments:
                problems.append(
                    f"{len(comments)} comment node(s) INSIDE <tracers>; TiXI counts them as "
                    f"children and art_check_tracer_children_xml aborts. Move them above "
                    f"<tracers>.")
            others = [n.nodeName for n in root.childNodes
                      if n.nodeType == n.ELEMENT_NODE and n.nodeName != "chemtracer"]
            if others:
                problems.append(f"non-chemtracer element children of <tracers>: {sorted(set(others))}")
            for el in [n for n in root.childNodes
                       if n.nodeType == n.ELEMENT_NODE and n.nodeName == "chemtracer"]:
                tid = el.getAttribute("id")
                if not tid:
                    problems.append("a <chemtracer> has no id attribute")
                    continue
                ids.append(tid)
                for tag in NEED:
                    if text_of(el, tag) is None:
                        problems.append(f"{tid}: <{tag}> missing")
                solve = text_of(el, "c_solve")
                if solve in NEED_LIFETIME and text_of(el, "lifetime") is None:
                    problems.append(f"{tid}: c_solve = {solve} requires <lifetime>")
                if text_of(el, "init_mode") == "1" and text_of(el, "init_name") is None:
                    problems.append(f"{tid}: init_mode = 1 requires <init_name>")
        dup = {i for i in ids if ids.count(i) > 1}
        if dup:
            problems.append(f"duplicate tracer ids: {sorted(dup)}")
        for a in ids:
            for b in ids:
                if a != b and b.startswith(a):
                    problems.append(
                        f"tracer id {a!r} is a prefix of {b!r}; ICON matches latbc variables "
                        f"by lowercased tracer name and would sum them")
        status = "PASS" if not problems else "FAIL"
        print(f"{path}: {len(ids)} chemtracer(s) {sorted(ids)} -> {status}")
        for p in problems:
            print(f"    {p}")
        if problems:
            bad_total += 1
    return 0 if bad_total == 0 else 2


if __name__ == "__main__":
    sys.exit(main())

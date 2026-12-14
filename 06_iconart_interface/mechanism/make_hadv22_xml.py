#!/usr/bin/env python3
"""T3 transport (A14: ART template 'on' = ihadv 22, beta_fct default) for the S8 tracer XMLs. icon-sens's
make_transport_xml.py accepts <chemtracer> elements only; the S8 XMLs also hold <meccatracer>s. Same rule:
every tracer carries exactly one <transport> line; 'hadv52aero' becomes 'on', 'OFF' (non-advected
radicals, O2, N2 in S8) is kept; the output must differ from the source in those lines and nothing else.
Usage: make_hadv22_xml.py <src.xml> <out.xml>"""
import difflib, re, sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()
blocks = re.findall(r'<(?:mecca|chem)tracer\s+id="\w+".*?</(?:mecca|chem)tracer>', s, re.S)
assert blocks and all(b.count('<transport ') == 1 for b in blocks), src
old = '<transport type="char">hadv52aero</transport>'
ntr = s.count(old)
noff = sum('<transport type="char">OFF</transport>' in b for b in blocks)
assert ntr + noff == len(blocks), (len(blocks), ntr, noff)
t = s.replace(old, '<transport type="char">on</transport>')
d = [l for l in difflib.unified_diff(s.splitlines(), t.splitlines(), lineterm='', n=0) if l[:1] in '+-' and l[:3] not in ('+++', '---')]
assert len(d) == 2 * ntr and all('<transport' in l for l in d), d[:4]
open(out, 'w').write(t)
print(f'{out}: {len(blocks)} tracers: {ntr} hadv52aero -> on (ihadv 22), {noff} OFF kept; {len(d)//2} lines changed, nothing else')

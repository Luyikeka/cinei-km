"""v4 stage 20: within-cell 0.05 weight layers, with the fallback chain (D-v4-3).

A weight layer decides how a 0.1 cell's mass is split among its four 0.05 children. It
only ever redistributes WITHIN a parent, so it can never change a provincial total.

The fallback chain, per parent cell, is the point of this module. Any candidate layer can
sum to ZERO inside a cell that nonetheless carries emissions (a rural cell with no
builtup; a cell where clipped DDf is everywhere negative). Then w = shp/shp.sum() is 0/0.
So:

    w = primary, clipped at >= 0
    if w.sum() <= eps in this parent:  try the next candidate
    if none survive:                   UNIFORM (0.25 each)   <- always terminates

Uniform is the honest terminator: it is exactly what a mass-conservative split with no
sub-cell information should do. Every build returns a CENSUS of how many cells fell to
each rung, and that census is written into the product metadata, because "90% of sector K
fell through to uniform" silently turns a dasymetric claim into a uniform-smear claim.
"""
import numpy as np

from v4.v4_common import H1, W1, blocks, unblocks

# Strict positivity, NOT an absolute epsilon. An absolute EPS is a trap here: DDf is
# ~1e-10 mol m-2 s-1, so any power-weighted form (ddf^2 ~ 1e-20) falls below a 1e-12
# threshold and EVERY cell silently falls through to uniform, which looks exactly like a
# scientific null result. The weights are scale-invariant by construction, so the only
# correct test is "is there any positive mass in this parent at all".
EPS = 0.0


def normalize_within_parent(a05):
    """(H5,W5) non-negative layer -> (H1,W1,4) weights summing to 1, plus a 'usable' flag.

    Parents whose candidate sums to ~0 get weights of 0 and usable=False; the caller
    fills them from the next rung of the chain.
    """
    b = np.maximum(blocks(np.nan_to_num(a05, nan=0.0)), 0.0)
    s = b.sum(-1)
    ok = s > EPS
    w = np.zeros_like(b)
    w[ok] = b[ok] / s[ok][:, None]
    return w, ok


def argmax_within_parent(a05):
    """Winner-take-all: all mass to the child with the largest (positive) value.

    This is the 'local maximum' reading of a weight layer. It is the right form for a
    layer that LOCATES something (a DDf hotspot, a plant) rather than one that measures a
    smoothly distributed quantity (builtup fraction).
    """
    b = np.maximum(blocks(np.nan_to_num(a05, nan=0.0)), 0.0)
    s = b.sum(-1)
    ok = s > EPS
    w = np.zeros_like(b)
    idx = b.argmax(-1)
    j, i = np.meshgrid(np.arange(H1), np.arange(W1), indexing="ij")
    w[j[ok], i[ok], idx[ok]] = 1.0
    return w, ok


def build_weights(chain, pred=None):
    """chain: ordered list of (name, (H1,W1,4) weights, usable-mask). Uniform terminates.

    Returns (w05, census). The census is reported two ways, and the MASS one is what
    matters: a rung can serve few cells but carry most of the emissions, or serve most of
    the map and carry almost none. Counting cells alone (including the 76% of the grid
    that is outside China and has no emissions at all) would report a reassuring number
    that means nothing.

      census["cells"][rung]  parent cells with predicted mass served by that rung
      census["mass"][rung]   FRACTION OF THE SECTOR'S EMISSIONS split by that rung
    """
    w = np.zeros((H1, W1, 4))
    filled = np.zeros((H1, W1), bool)
    rung = np.full((H1, W1), -1, np.int8)
    names = []
    for k, (name, wi, ok) in enumerate(chain):
        take = ok & ~filled
        w[take] = wi[take]
        rung[take] = k
        filled |= take
        names.append(name)
    w[~filled] = 0.25
    names.append("uniform")
    assert np.allclose(w.sum(-1), 1.0, atol=1e-9), "weights do not sum to 1 within a parent"

    emit = np.ones((H1, W1), bool) if pred is None else (pred > 0)
    tot = 1.0 if pred is None else max(float(pred.sum()), 1e-30)
    cells, mass = {}, {}
    for k, name in enumerate(names):
        sel = (rung == k) if k < len(chain) else (rung == -1)
        cells[name] = int((sel & emit).sum())
        mass[name] = 1.0 if pred is None else float(pred[sel].sum()) / tot
    return unblocks(w), dict(cells=cells, mass=mass)

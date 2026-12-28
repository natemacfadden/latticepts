# =============================================================================
#    Copyright (C) 2026  Nate MacFadden for the Liam McAllister Group
#
#    This program is free software: you can redistribute it and/or modify
#    it under the terms of the GNU General Public License as published by
#    the Free Software Foundation, either version 3 of the License, or
#    (at your option) any later version.
#
#    This program is distributed in the hope that it will be useful,
#    but WITHOUT ANY WARRANTY; without even the implied warranty of
#    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#    GNU General Public License for more details.
#
#    You should have received a copy of the GNU General Public License
#    along with this program.  If not, see <https://www.gnu.org/licenses/>.
# =============================================================================
#
# -----------------------------------------------------------------------------
# Description:  Removal of redundant constraints before box_enum's search.
# -----------------------------------------------------------------------------
"""
Drop rows of ``H x >= rhs`` that cannot change the set of integer points in
the box ``|x_i| <= B``.

Why: the kernel checks every row at every search node, so redundant rows cost
time without pruning anything. Some inputs are mostly redundant; Manwe keeps 9
of its 73 rows, and counting at B=19 got ~11x faster.

Rows are tested one at a time, each against the rows still kept plus the box,
so the integer point set never changes. Row r is dropped when the LP
    min H[r] @ x  s.t.  H[kept] @ x >= rhs[kept],  |x_i| <= B   (x real)
has a minimum above ``rhs[r] - 1``: integer x makes ``H[r] @ x`` an integer, so
every integer point then has ``H[r] @ x >= rhs[r]``. A margin of 1/2 keeps
floating-point error from dropping a needed row. Rows whose LP fails, or whose
scale makes that margin unsafe, are kept.

Reduction against box B is valid for every smaller box too.
"""

import numpy as np

# the LP minimum must exceed rhs - 1 by this much before a row is dropped
_MARGIN = 0.5
# keep rows whose LP magnitudes could carry an error near _MARGIN (HiGHS
# tolerances are ~1e-7 relative; 1e-6 adds headroom)
_REL_ERR = 1e-6


def reduce_rows(H, rhs, B):
    """
    Return ``(H_kept, rhs_kept)``: the rows of ``H x >= rhs`` that are not
    implied, over the integers in ``|x_i| <= B``, by the other kept rows.

    Returns the input unchanged if scipy is unavailable.

    Parameters
    ----------
    H : ndarray of shape (N_hyps, dim), integer
    rhs : ndarray of shape (N_hyps,), integer
    B : int
        Box half-width.

    Returns
    -------
    H_kept, rhs_kept : ndarray
        Same dtypes as the input; a subset of the rows, in their input order.
    """
    H = np.asarray(H)
    rhs = np.asarray(rhs)
    n_hyps, dim = H.shape
    if n_hyps == 0:
        return H, rhs

    Hf = H.astype(np.float64)
    rf = rhs.astype(np.float64)
    row_l1 = np.abs(Hf).sum(axis=1)

    # free pass: a row the whole box satisfies (its minimum over the box,
    # -B*|H[r]|_1, already meets rhs) needs no LP
    keep = (-float(B) * row_l1) < rf
    # (an all-zero row with rhs > 0 is kept: it makes the set empty)
    keep |= (row_l1 == 0) & (rf > 0)

    kept = list(np.flatnonzero(keep))
    fast = _reduce_highs(Hf, rf, row_l1, B, kept)
    if fast is not None:
        kept = np.array(fast, dtype=np.intp)
        return H[kept], rhs[kept]

    try:
        from scipy.optimize import linprog
    except ImportError:
        return H[keep], rhs[keep]

    bounds = [(-B, B)] * dim
    i = 0
    while i < len(kept):
        r = kept[i]
        if row_l1[r] == 0:
            i += 1
            continue
        # error guard: the LP objective is at most |rhs| + B*|H[r]|_1 in size
        scale = abs(rf[r]) + B * row_l1[r]
        if _REL_ERR * scale >= _MARGIN / 2:
            i += 1
            continue
        others = kept[:i] + kept[i+1:]
        try:
            res = linprog(Hf[r],
                          A_ub=-Hf[others] if others else None,
                          b_ub=-rf[others] if others else None,
                          bounds=bounds, method="highs")
        except ValueError:
            i += 1
            continue
        if res.status == 2:
            # kept rows + box have no real point, so no integer point either;
            # stop here: the kernel will find the set empty
            break
        if res.status == 0 and res.fun > rf[r] - 1 + _MARGIN:
            kept.pop(i)          # implied: drop it, test the next row in place
        else:
            i += 1

    kept = np.array(kept, dtype=np.intp)
    return H[kept], rhs[kept]


def _highs_class():
    """A HiGHS solver class: the highspy package if installed, else the copy
    bundled with scipy (private, so any failure just means None)."""
    try:
        import highspy
        return highspy.Highs
    except ImportError:
        pass
    try:
        from scipy.optimize._highspy import _core
        return _core._Highs
    except ImportError:
        return None


def _reduce_highs(Hf, rf, row_l1, B, kept):
    """
    Same greedy test as the linprog loop in reduce_rows, on one persistent
    HiGHS model: switch row r off, minimize H[r] @ x from the previous basis
    (warm start), then leave it off if dropped or switch it back on. About
    10x faster than a fresh linprog per row (Manwe: ~6 ms vs ~56 ms), since
    each re-solve takes a few pivots and skips scipy's input handling.

    Returns the kept row indices, or None if HiGHS is unavailable or anything
    unexpected happens (the caller then uses linprog).
    """
    Highs = _highs_class()
    if Highs is None or not kept:
        return None
    try:
        m = len(kept)
        d = Hf.shape[1]
        A = Hf[kept]
        lo = rf[kept]
        INF = 1e30          # HiGHS treats values >= 1e20 as infinite
        h = Highs()
        h.setOptionValue("output_flag", False)
        h.addVars(d, np.full(d, -float(B)), np.full(d, float(B)))
        rows, cols = np.nonzero(A)
        starts = np.searchsorted(rows, np.arange(m)).astype(np.int32)
        h.addRows(m, lo, np.full(m, INF), len(rows), starts,
                  cols.astype(np.int32), A[rows, cols])
        all_cols = np.arange(d, dtype=np.int32)

        out = []
        for i in range(m):
            r = kept[i]
            scale = abs(rf[r]) + B * row_l1[r]
            if row_l1[r] == 0 or _REL_ERR * scale >= _MARGIN / 2:
                out.append(r)
                continue
            h.changeRowBounds(i, -INF, INF)
            h.changeColsCost(d, all_cols, A[i])
            h.run()
            status = str(h.getModelStatus())
            if status.endswith("kInfeasible"):
                # kept rows + box have no real point: stop, keep the rest
                h.changeRowBounds(i, lo[i], INF)
                return out + kept[i:]
            if (status.endswith("kOptimal")
                    and h.getInfo().objective_function_value
                        > rf[r] - 1 + _MARGIN):
                continue                      # implied: leave it switched off
            h.changeRowBounds(i, lo[i], INF)
            out.append(r)
        return out
    except Exception:
        return None

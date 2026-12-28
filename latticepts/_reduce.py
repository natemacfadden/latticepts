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
time without pruning anything, and they hide structure the count-only search
exploits (columns that share no row). Some inputs are mostly redundant; Manwe
keeps 9 of its 73 rows.

Rows are tested one at a time, each against the rows still kept plus the box,
so the integer point set never changes. The test is an LP-duality certificate
(see reduce_rows.h): a row is dropped only when a recomputed lower bound on it
over the other rows exceeds ``rhs - 1`` by 1/2 (integer x makes ``H[r] @ x``
an integer). Reduction against box B is valid for every smaller box too.
"""

import numpy as np


def reduce_rows(H, rhs, B):
    """
    Return ``(H_kept, rhs_kept)``: the rows of ``H x >= rhs`` that are not
    implied, over the integers in ``|x_i| <= B``, by the other kept rows.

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
    from .box_enum import _reduce_rows_mask   # compiled; imported lazily

    H = np.asarray(H)
    rhs = np.asarray(rhs)
    n_hyps = H.shape[0]
    if n_hyps == 0:
        return H, rhs

    row_l1 = np.abs(H.astype(np.int64)).sum(axis=1)
    # free pass: a row the whole box satisfies (its minimum over the box,
    # -B*|H[r]|_1, already meets rhs) needs no LP; an all-zero row with
    # rhs > 0 is kept (it makes the set empty)
    keep = ((-int(B) * row_l1) < rhs) | ((row_l1 == 0) & (rhs > 0))
    keep = keep.astype(np.int8)
    if keep.sum() > 1:
        _reduce_rows_mask(H, rhs, int(B), keep)
    kept = np.flatnonzero(keep)
    return H[kept], rhs[kept]

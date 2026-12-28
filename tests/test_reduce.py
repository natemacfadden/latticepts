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
"""
Tests for redundant-row removal (latticepts._reduce, box_enum's reduce_rows)
and the count-only last-component shortcut in the kernels.
"""

import numpy as np
import pytest

from latticepts import box_enum
from latticepts._reduce import reduce_rows
from conftest import _sort_rows, _brute_force
from test_manwe import H as H_MANWE

BIG = 10**12


def _random_redundant(seed, dim, n_rows):
    """Rows with small entries, plus loose copies of them (shifted rhs) and
    integer-equivalent multiples, so the reduction has plenty to remove."""
    rng = np.random.default_rng(seed)
    H = rng.integers(-3, 4, size=(n_rows, dim))
    H = H[np.abs(H).sum(1) > 0]
    rhs = rng.integers(-6, 1, size=len(H))
    extra_H = [H, H, 2 * H]
    extra_r = [rhs, rhs - rng.integers(1, 4, size=len(H)), 2 * rhs - 1]
    H = np.concatenate(extra_H).astype(np.int32)
    rhs = np.concatenate(extra_r).astype(np.int32)
    perm = rng.permutation(len(H))
    return np.ascontiguousarray(H[perm]), np.ascontiguousarray(rhs[perm])


@pytest.mark.parametrize("seed", range(12))
def test_reduce_keeps_integer_points(seed):
    """Reduced system has exactly the same integer points as the input."""
    dim = 2 + seed % 3
    B = 4
    H, rhs = _random_redundant(seed, dim, 5)
    Hr, rr = reduce_rows(H, rhs, B)
    assert len(Hr) < len(H)          # the duplicates at least must go
    assert _brute_force(Hr, B, rr) == _brute_force(H, B, rhs)


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("count_only", [False, True])
@pytest.mark.parametrize("parallel", [False, True])
def test_box_enum_reduce_modes_agree(seed, count_only, parallel):
    """reduce_rows=True / False / None all give the same points and count."""
    dim = 3 + seed % 3
    B = 5
    H, rhs = _random_redundant(100 + seed, dim, 6)
    outs = []
    for mode in (False, True, None):
        res, status, _ = box_enum(B, H, rhs, max_N_out=10**6, max_N_nodes=BIG,
                                  count_only=count_only, parallel=parallel,
                                  reduce_rows=mode)
        assert status == 0
        outs.append(res if count_only else _sort_rows(res))
    for o in outs[1:]:
        if count_only:
            assert o == outs[0]
        else:
            np.testing.assert_array_equal(o, outs[0])


def test_reduce_integer_margin():
    """2x >= 1 and x >= 1 have the same integer points; one row suffices."""
    H = np.array([[2, 0], [1, 0], [0, 1], [0, -1]], dtype=np.int32)
    rhs = np.array([1, 1, -3, -3], dtype=np.int32)
    Hr, rr = reduce_rows(H, rhs, 5)
    assert len(Hr) == 3
    assert _brute_force(Hr, 5, rr) == _brute_force(H, 5, rhs)


def test_reduce_keeps_unsatisfiable_zero_row():
    H = np.array([[0, 0], [1, 0]], dtype=np.int32)
    rhs = np.array([1, 0], dtype=np.int32)
    Hr, rr = reduce_rows(H, rhs, 3)
    n, status, _ = box_enum(3, Hr, rr, 10, count_only=True, reduce_rows=False)
    assert n == 0 and status == 0


@pytest.mark.parametrize("B", [3, 6, 9])
@pytest.mark.parametrize("rhs_val", [-1, 0, 1])
def test_manwe_reduce_counts(B, rhs_val):
    """Manwe is mostly redundant rows; counts must not change."""
    H = np.ascontiguousarray(H_MANWE, dtype=np.int32)
    ref = box_enum(B, H, rhs_val, 1, max_N_nodes=BIG, count_only=True,
                   parallel=False, reduce_rows=False)[0]
    for parallel in (False, True):
        n, status, _ = box_enum(B, H, rhs_val, 1, max_N_nodes=BIG,
                                count_only=True, parallel=parallel,
                                reduce_rows=True)
        assert (n, status) == (ref, 0)
    Hr, _ = reduce_rows(H, np.full(len(H), rhs_val), B)
    assert len(Hr) < len(H)


# --- count-only last-component shortcut --------------------------------------

@pytest.mark.parametrize("cap", [1, 2, 5, 17, 60, 333, 2000])
def test_count_shortcut_matches_materialize_under_node_cap(cap):
    """The serial count-only shortcut tallies leaves in bulk; it must stop at
    the same node, with the same partial count and status, as the
    leaf-by-leaf materializing search."""
    H = np.ascontiguousarray(H_MANWE, dtype=np.int32)
    mat_pts, mat_status, mat_nodes = box_enum(
        6, H, -1, max_N_out=10**6, max_N_nodes=cap, parallel=False,
        reduce_rows=False)
    cnt, cnt_status, cnt_nodes = box_enum(
        6, H, -1, max_N_out=10**6, max_N_nodes=cap, count_only=True,
        parallel=False, reduce_rows=False)
    assert (cnt, cnt_status, cnt_nodes) == (len(mat_pts), mat_status, mat_nodes)


@pytest.mark.parametrize("rhs_val", [-1, 1])
def test_count_shortcut_nodes_unchanged(rhs_val):
    """N_nodes still counts leaves, so count and materialize agree, and the
    serial and parallel counts agree."""
    H = np.ascontiguousarray(H_MANWE, dtype=np.int32)
    pts, _, n_mat = box_enum(8, H, rhs_val, 10**7, max_N_nodes=BIG,
                             parallel=False, reduce_rows=False)
    c_s, _, n_s = box_enum(8, H, rhs_val, 1, max_N_nodes=BIG, count_only=True,
                           parallel=False, reduce_rows=False)
    c_p, _, _ = box_enum(8, H, rhs_val, 1, max_N_nodes=BIG, count_only=True,
                         parallel=True, reduce_rows=False)
    assert c_s == c_p == len(pts)
    assert n_s == n_mat


def test_count_shortcut_primitive_unaffected():
    """primitive=True keeps visiting leaves (the gcd filter needs them)."""
    H = np.ascontiguousarray(H_MANWE, dtype=np.int32)
    pts, _, _ = box_enum(6, H, -1, 10**6, max_N_nodes=BIG, primitive=True,
                         parallel=False, reduce_rows=False)
    for parallel in (False, True):
        c, _, _ = box_enum(6, H, -1, 1, max_N_nodes=BIG, count_only=True,
                           primitive=True, parallel=parallel, reduce_rows=False)
        assert c == len(pts)


def test_dim1_count():
    H = np.array([[1], [-1]], dtype=np.int32)
    for parallel in (False, True):
        c, status, _ = box_enum(5, H, np.array([-2, -3], dtype=np.int32), 1,
                                count_only=True, parallel=parallel,
                                reduce_rows=False)
        assert (c, status) == (6, 0)


def _linprog_reduce(H, rhs, B):
    """Independent oracle: the same greedy test with scipy's linprog, keeping
    rows whose LP minimum is not clearly above rhs - 1."""
    from scipy.optimize import linprog
    kept = [r for r in range(len(H)) if -B * np.abs(H[r]).sum() < rhs[r]]
    i = 0
    while i < len(kept):
        r = kept[i]
        others = kept[:i] + kept[i+1:]
        res = linprog(H[r].astype(float),
                      A_ub=-H[others].astype(float) if others else None,
                      b_ub=-rhs[others].astype(float) if others else None,
                      bounds=[(-B, B)] * H.shape[1], method="highs")
        if res.status == 0 and res.fun > rhs[r] - 0.5:
            kept.pop(i)
        else:
            i += 1
    return kept


@pytest.mark.parametrize("seed", range(10))
def test_reduce_matches_linprog_oracle(seed):
    """The C certificate reduction removes the same rows as an independent
    linprog reduction (both greedy in row order), and keeps the points."""
    pytest.importorskip("scipy")
    dim = 2 + seed % 4
    H, rhs = _random_redundant(200 + seed, dim, 5)
    Hc, rc = reduce_rows(H, rhs, 4)
    kept = _linprog_reduce(H.astype(np.int64), rhs.astype(np.int64), 4)
    assert len(Hc) == len(kept)
    assert _brute_force(Hc, 4, rc) == _brute_force(H, 4, rhs)


def test_reduce_manwe_matches_linprog_oracle():
    pytest.importorskip("scipy")
    H = np.ascontiguousarray(H_MANWE, dtype=np.int32)
    for rhs_val in (-1, 0, 1):
        rhs = np.full(len(H), rhs_val, dtype=np.int32)
        for B in (5, 30):
            Hc, _ = reduce_rows(H, rhs, B)
            assert len(Hc) == len(_linprog_reduce(H.astype(np.int64),
                                                  rhs.astype(np.int64), B))


# --- count-only product shortcut (last component independent) ----------------

def _sparse_random(seed, dim, n_rows):
    """Sparse rows (1-2 nonzeros), so the last searched component often shares
    no row with the next ones and the product shortcut fires."""
    rng = np.random.default_rng(seed)
    H = np.zeros((n_rows, dim), dtype=np.int32)
    for j in range(n_rows):
        cols = rng.choice(dim, size=int(rng.integers(1, 3)), replace=False)
        H[j, cols] = rng.choice([-3, -2, -1, 1, 2, 3], size=len(cols))
    rhs = rng.integers(-5, 2, size=n_rows).astype(np.int32)
    return H, rhs


@pytest.mark.parametrize("seed", range(40))
def test_count_product_shortcut_vs_brute_force(seed):
    dim = 2 + seed % 4
    B = 3
    H, rhs = _sparse_random(300 + seed, dim, 2 + seed % 5)
    ref = len(_brute_force(H, B, rhs))
    for parallel in (False, True):
        c, status, _ = box_enum(B, H, rhs, 1, max_N_nodes=BIG, count_only=True,
                                parallel=parallel, reduce_rows=False)
        assert (c, status) == (ref, 0)
        pts, status, _ = box_enum(B, H, rhs, 10**6, max_N_nodes=BIG,
                                  parallel=parallel, reduce_rows=False)
        assert (len(pts), status) == (ref, 0)


@pytest.mark.parametrize("dim", [1, 2, 3, 5])
def test_count_product_shortcut_fully_independent(dim):
    """Box-like constraints only (every column alone): K = dim - 1."""
    H = np.vstack([np.eye(dim, dtype=np.int32), -np.eye(dim, dtype=np.int32)])
    rhs = np.array([-1] * dim + [-2] * dim, dtype=np.int32)  # -1 <= x <= 2
    for parallel in (False, True):
        c, status, _ = box_enum(4, H, rhs, 1, count_only=True,
                                parallel=parallel, reduce_rows=False)
        assert (c, status) == (4 ** dim, 0)


@pytest.mark.parametrize("B", [5, 12, 20])
def test_manwe_reduced_count_matches_full(B):
    """Manwe's reduced rows trigger the product shortcut (its last two
    searched columns share no row); counts must match the full system."""
    H = np.ascontiguousarray(H_MANWE, dtype=np.int32)
    ref = box_enum(B, H, 1, 1, max_N_nodes=BIG, count_only=True,
                   parallel=False, reduce_rows=False)[0]
    Hr, rr = reduce_rows(H, np.full(len(H), 1, dtype=np.int32), B)
    for parallel in (False, True):
        c, status, _ = box_enum(B, np.ascontiguousarray(Hr), rr, 1,
                                max_N_nodes=BIG, count_only=True,
                                parallel=parallel, reduce_rows=False)
        assert (c, status) == (ref, 0)
    if B <= 12:   # materialize path (Pass 1 uses the shortcut in parallel)
        for parallel in (False, True):
            pts, status, _ = box_enum(B, np.ascontiguousarray(Hr), rr, 10**7,
                                      max_N_nodes=BIG, parallel=parallel,
                                      reduce_rows=False)
            assert (len(pts), status) == (ref, 0)

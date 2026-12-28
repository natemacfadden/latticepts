#ifndef REDUCE_ROWS_H
#define REDUCE_ROWS_H

// Redundant-row removal for box_enum (see latticepts/_reduce.py for the why).
//
// For each kept row r, in order, decide whether every integer point of the box
// |x_k| <= B satisfying the other kept rows also satisfies row r; if so, drop
// it. Rows are decided one at a time against the rows still kept, so the
// integer point set never changes.
//
// The test is LP duality. For any lam >= 0 over the other kept rows S,
//     H[r] @ x  >=  lam @ rhs[S] - B * |H[r] - lam @ H[S]|_1
// for every x in the box satisfying S (weak duality; exact arithmetic). H[r]@x
// is an integer for integer x, so if that bound exceeds rhs[r] - 1, row r is
// implied over the integers. A small dense primal simplex on the dual LP
//     max  lam @ rhs[S] - B * sum(u + v)
//     s.t. lam @ H[S] + u - v = H[r],   lam, u, v >= 0
// finds a good lam (the slack basis u or v is feasible from the start, so no
// phase 1). The bound is then recomputed from lam, and the row is dropped only
// if it clears rhs[r] - 1 by REDUCE_MARGIN. Numerical trouble in the simplex
// can therefore only keep a row that could have gone, never drop a needed one.

#include <stdint.h>

// Returns 0 normally, 1 if some LP showed the kept rows plus the box have no
// real point (the set is empty; rows after that point are all kept), -1 on
// allocation failure (nothing dropped). keep[] (length m) holds 1 for rows to
// consider and 0 for rows already dropped; it is updated in place.
int reduce_rows_c(const int *H, const int *rhs, int m, int d, int B,
                  int8_t *keep);

#ifdef BOX_ENUM_IMPLEMENTATION

#include <math.h>
#include <stdlib.h>

#define REDUCE_MARGIN 0.5
#define REDUCE_EPS    1e-9

// minimize c^T y over the tableau (rows x cols, row-major, last column = rhs),
// basis[i] = basic column of row i; Bland's rule (no cycling). Returns 0 at an
// optimum, 1 if unbounded, 2 at the iteration cap.
static int rr_simplex(double *T, int rows, int cols, int *basis,
                      const double *cost, double *red)
{
    int W = cols + 1;
    int cap = 50 * (rows + cols) + 100;
    for (int it = 0; it < cap; ++it) {
        // reduced costs red_j = cost_j - sum_i cost[basis_i] T[i][j]
        int enter = -1;
        for (int j = 0; j < cols; ++j) {
            double rj = cost[j];
            for (int i = 0; i < rows; ++i) rj -= cost[basis[i]] * T[i*W + j];
            red[j] = rj;
            if (rj < -REDUCE_EPS) { enter = j; break; }   // Bland: first
        }
        if (enter < 0) return 0;
        int leave = -1;
        double best = 0;
        for (int i = 0; i < rows; ++i) {
            double a = T[i*W + enter];
            if (a > REDUCE_EPS) {
                double q = T[i*W + cols] / a;
                if (leave < 0 || q < best - REDUCE_EPS
                    || (q <= best + REDUCE_EPS && basis[i] < basis[leave])) {
                    leave = i; best = q;
                }
            }
        }
        if (leave < 0) return 1;
        double p = T[leave*W + enter];
        for (int j = 0; j <= cols; ++j) T[leave*W + j] /= p;
        for (int i = 0; i < rows; ++i) {
            if (i == leave) continue;
            double f = T[i*W + enter];
            if (f == 0) continue;
            for (int j = 0; j <= cols; ++j) T[i*W + j] -= f * T[leave*W + j];
        }
        basis[leave] = enter;
    }
    return 2;
}

int reduce_rows_c(const int *H, const int *rhs, int m, int d, int B,
                  int8_t *keep)
{
    int maxcols = m + 2*d;
    double *T    = malloc(sizeof(double) * (size_t)d * (maxcols + 1));
    double *cost = malloc(sizeof(double) * (size_t)maxcols);
    double *red  = malloc(sizeof(double) * (size_t)maxcols);
    double *lam  = malloc(sizeof(double) * (size_t)maxcols);
    int *basis   = malloc(sizeof(int) * (size_t)(d > 0 ? d : 1));
    int *cols_of = malloc(sizeof(int) * (size_t)(m > 0 ? m : 1));
    if (!T || !cost || !red || !lam || !basis || !cols_of) {
        free(T); free(cost); free(red); free(lam); free(basis); free(cols_of);
        return -1;
    }
    int status = 0;

    for (int r = 0; r < m; ++r) {
        if (!keep[r]) continue;
        double l1 = 0;
        for (int k = 0; k < d; ++k) l1 += fabs((double)H[r*d + k]);
        if (l1 == 0) continue;

        // columns: lam_s for kept s != r, then u_0..u_{d-1}, v_0..v_{d-1}
        int n = 0;
        for (int s = 0; s < m; ++s)
            if (keep[s] && s != r) cols_of[n++] = s;
        int cols = n + 2*d, W = cols + 1;
        for (int k = 0; k < d; ++k) {
            double ck = (double)H[r*d + k];
            double sg = ck >= 0 ? 1.0 : -1.0;     // keep the rhs column >= 0
            for (int t = 0; t < n; ++t)
                T[k*W + t] = sg * (double)H[cols_of[t]*d + k];
            for (int t = 0; t < 2*d; ++t) T[k*W + n + t] = 0;
            T[k*W + n + k]     =  sg;             // u_k
            T[k*W + n + d + k] = -sg;             // v_k
            T[k*W + cols] = fabs(ck);
            basis[k] = (sg > 0) ? n + k : n + d + k;
        }
        for (int t = 0; t < n; ++t) cost[t] = -(double)rhs[cols_of[t]];
        for (int t = 0; t < 2*d; ++t) cost[n + t] = (double)B;

        int st = rr_simplex(T, d, cols, basis, cost, red);
        if (st == 1) { status = 1; break; }       // dual unbounded: no point
        if (st != 0) continue;                    // cap: keep the row

        // certificate: lam from the basis, clamped >= 0, bound recomputed
        for (int t = 0; t < n; ++t) lam[t] = 0;
        for (int i = 0; i < d; ++i)
            if (basis[i] < n) lam[basis[i]] = fmax(0.0, T[i*W + cols]);
        double bound = 0, mag = 0;
        for (int t = 0; t < n; ++t) {
            bound += lam[t] * rhs[cols_of[t]];
            mag   += fabs(lam[t] * rhs[cols_of[t]]);
        }
        for (int k = 0; k < d; ++k) {
            double res = (double)H[r*d + k], rmag = fabs(res);
            for (int t = 0; t < n; ++t) {
                double a = lam[t] * (double)H[cols_of[t]*d + k];
                res -= a; rmag += fabs(a);
            }
            bound -= (double)B * fabs(res);
            mag   += (double)B * rmag;
        }
        // rounding in the recomputation is at most ~1e-15 * mag; 1e-9 is slack
        if (bound - 1e-9 * mag > (double)rhs[r] - 1.0 + REDUCE_MARGIN)
            keep[r] = 0;
    }

    free(T); free(cost); free(red); free(lam); free(basis); free(cols_of);
    return status;
}

#undef REDUCE_MARGIN
#undef REDUCE_EPS

#endif // BOX_ENUM_IMPLEMENTATION
#endif // REDUCE_ROWS_H

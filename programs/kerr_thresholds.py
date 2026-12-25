#!/usr/bin/env python3
"""Thresholds of the static axisymmetric spin-2 mode of Kerr black holes, in floating point (no error bounds).

The operator is (L h)_ab = Box h_ab + c R_acbd h^cd with c = 2, on symmetric tensors that do not depend on t and phi, are
invariant under (t,phi) -> -(t,phi), and even under theta -> pi - theta. Units: horizon radius r_+ = 1, spin parameter a = s,
so that 2 M = 1 + s^2 and a/M = 2 s/(1+s^2). An eigenvalue mu > 0 of L with a regular decaying eigenfunction is a threshold:
m r_+ = sqrt(mu), m M = sqrt(mu) (1 + s^2)/2.

A tensor is written as six smooth functions of (r, y = cos theta) times six basis tensors that are regular at the horizon and
on the axis. The functions are 1/r^2 times polynomials (Chebyshev in 1/r, Legendre in y), and L is imposed at Gauss points.

Tests: 1. L annihilates the Hessian of a harmonic function (exact identity on every Kerr metric).  2. The Ricci tensor is 0.
3. Spin 0 gives the known number p_* = 0.876160.  4. One eigenvalue with real part > 0.02 at each spin, and it is real.
5. Two resolutions agree, and the table of the paper is reproduced.  6. The rounded values 0.44 and 1.73 (a/M = 0, 0.998)
of W. E. East and N. Siemonsen, arXiv:2309.05096.
Controls: with the wrong coefficient c = 1.9 tests 1 and 3 have to fail.
"""
import sys
import numpy as np
from numpy.polynomial import chebyshev as Ch, legendre as Le

IDX = [(0, 0), (0, 3), (3, 3), (1, 1), (1, 2), (2, 2)]        # components (t, r, y, phi)
PSTAR = 0.876160402                                            # known value of m r_+ at spin 0


class T2:
    """Second order Taylor arithmetic in (r, y): f, f_r, f_y, f_rr, f_ry, f_yy."""

    def __init__(self, c):
        self.c = np.array(c, float)

    @staticmethod
    def of(q):
        return q if isinstance(q, T2) else T2([q, 0, 0, 0, 0, 0])

    def __add__(self, q):
        return T2(self.c + T2.of(q).c)
    __radd__ = __add__

    def __neg__(self):
        return T2(-self.c)

    def __sub__(self, q):
        return self + (-T2.of(q))

    def __rsub__(self, q):
        return T2.of(q) - self

    def __mul__(self, q):
        f, fr, fy, frr, fry, fyy = self.c
        g, gr, gy, grr, gry, gyy = T2.of(q).c
        return T2([f*g, fr*g + f*gr, fy*g + f*gy, frr*g + 2*fr*gr + f*grr,
                   fry*g + fr*gy + fy*gr + f*gry, fyy*g + 2*fy*gy + f*gyy])
    __rmul__ = __mul__

    def inv(self):
        f, fr, fy, frr, fry, fyy = self.c
        return T2([1/f, -fr/f**2, -fy/f**2, 2*fr*fr/f**3 - frr/f**2,
                   2*fr*fy/f**3 - fry/f**2, 2*fy*fy/f**3 - fyy/f**2])

    def __truediv__(self, q):
        return self * T2.of(q).inv()

    def __rtruediv__(self, q):
        return T2.of(q) * self.inv()


def fields(R, Y, a):
    """Kerr metric with r_+ = 1, its inverse, and the six regular basis tensors, with derivatives up to order 2."""
    r, y = T2([R, 1, 0, 0, 0, 0]), T2([Y, 0, 1, 0, 0, 0])
    S, D, w, h = r*r + a*a*y*y, (r - 1)*(r - a*a), 1 - y*y, r*r + a*a
    e0, e3, d1, d2 = [1, 0, 0, -a*w], [-a, 0, 0, h], [0, 1, 0, 0], [0, 0, 1, 0]
    v0, v3 = [h, 0, 0, a], [a*w, 0, 0, 1]

    def sq(p, q):
        return [[(T2.of(p[i])*q[k] + T2.of(q[i])*p[k])*0.5 for k in range(4)] for i in range(4)]

    def mul(f, t):
        return [[f*t[i][k] for k in range(4)] for i in range(4)]

    def add(*ts):
        return [[sum((t[i][k] for t in ts), T2.of(0)) for k in range(4)] for i in range(4)]

    t00, t11, t22, t33 = mul(D/S, sq(e0, e0)), mul(S/D, sq(d1, d1)), mul(S/w, sq(d2, d2)), mul(w/S, sq(e3, e3))
    g = add(mul(T2.of(-1), t00), t11, t22, t33)
    gi = add(mul(-1/(D*S), sq(v0, v0)), mul(1/(w*S), sq(v3, v3)), mul(D/S, sq(d1, d1)), mul(w/S, sq(d2, d2)))
    basis = [add(t11, mul(T2.of(-1), t00)), mul(D, t00), add(t22, t33), mul(w, t33),
             mul(2*S, sq(d1, d2)), mul(2*D*w/S, sq(e0, e3))]

    def arr(t):
        return np.array([[t[i][k].c for k in range(4)] for i in range(4)]).transpose(2, 0, 1)
    return arr(g), arr(gi), [arr(b) for b in basis]


def christoffel(gg, ii):
    I, Ir, Iy = ii[0], ii[1], ii[2]
    z = np.zeros((4, 4))
    d1, d1r, d1y = np.array([z, gg[1], gg[2], z]), np.array([z, gg[3], gg[4], z]), np.array([z, gg[4], gg[5], z])

    def low(d):
        return (np.einsum('ceb->ecb', d) + np.einsum('bec->ecb', d) - d)/2
    L, Lr, Ly = low(d1), low(d1r), low(d1y)
    up = lambda A, B: np.einsum('ae,ecb->acb', A, B)
    G = up(I, L)                                               # Gamma^a_{cb}
    dG = np.zeros((4, 4, 4, 4))
    dG[1], dG[2] = up(Ir, L) + up(I, Lr), up(Iy, L) + up(I, Ly)
    return G, dG


def operator(R, Y, s, c):
    """Matrices K_k with (L h) = sum_k K_k (d_k u), d_k u = u, u_r, u_y, u_rr, u_yy, in the basis; max |Ricci|; basis at the point."""
    gg, ii, bs = fields(R, Y, s)
    G, dG = christoffel(gg, ii)
    I = ii[0]
    Rm = (np.einsum('cadb->abcd', dG) - np.einsum('dacb->abcd', dG)
          + np.einsum('ace,edb->abcd', G, G) - np.einsum('ade,ecb->abcd', G, G))
    Ric = np.einsum('abad->bd', Rm)
    Rl = np.einsum('ae,ebcd->abcd', gg[0], Rm)
    A = lambda k, h: -(G[:, k, :].T @ h + h @ G[:, k, :])
    dA = lambda k, h: -(dG[k][:, k, :].T @ h + h @ dG[k][:, k, :])
    V = np.einsum('cd,ecd->e', I, G)
    M = np.array([[b[0][i] for b in bs] for i in IDX])
    K = np.zeros((5, 6, 6))
    for j, b in enumerate(bs):
        h, hr, hy, hrr, hyy = b[0], b[1], b[2], b[3], b[5]
        t = (I[1, 1]*(hrr + dA(1, h) + 2*A(1, hr) + A(1, A(1, h)))
             + I[2, 2]*(hyy + dA(2, h) + 2*A(2, hy) + A(2, A(2, h))))
        for p in (0, 3):
            for q in (0, 3):
                t = t + I[p, q]*A(p, A(q, h))
        t = t - V[1]*(hr + A(1, h)) - V[2]*(hy + A(2, h)) + c*np.einsum('acbd,cd->ab', Rl, I @ h @ I)
        parts = [t, 2*I[1, 1]*(hr + A(1, h)) - V[1]*h, 2*I[2, 2]*(hy + A(2, h)) - V[2]*h, I[1, 1]*h, I[2, 2]*h]
        for k in range(5):
            K[k, :, j] = np.linalg.solve(M, np.array([parts[k][i] for i in IDX]))
    return K, abs(Ric).max(), M


def spectrum(s, nr, ny, c=2.0):
    """Eigenvalues of L with real part > 0.02 (all others are remnants of the continuous spectrum on (-infinity, 0])."""
    xs = (1 + np.cos(np.pi*(np.arange(nr) + .5)/nr))/2
    ys = Le.leggauss(2*ny)[0]
    ys = ys[ys > 0]
    N = 6*nr*ny
    P, Q, ric, row = np.zeros((N, N)), np.zeros((N, N)), 0.0, 0
    base = [Ch.Chebyshev(e, domain=[0, 1]) for e in np.eye(nr)]
    cx = [[b, b.deriv(1), b.deriv(2)] for b in base]
    for x in xs:                                               # x = 1/r
        f0, f1, f2 = (np.array([b[k](x) for b in cx]) for k in range(3))
        u0, ux, uxx = x*x*f0, 2*x*f0 + x*x*f1, 2*f0 + 4*x*f1 + x*x*f2
        ur, urr = -x*x*ux, x**4*uxx + 2*x**3*ux
        for yy in ys:
            K, q, _ = operator(1/x, yy, s, c)
            ric = max(ric, q)
            for j in range(6):
                odd = 1 if j == 4 else 0                       # the (r, theta) component is odd in y
                p = [[], [], []]
                for m in range(ny):
                    e = np.zeros(2*m + odd + 1)
                    e[-1] = 1
                    for k in range(3):
                        p[k].append(Le.legval(yy, Le.legder(e, k) if k else e))
                bl = [np.outer(a, b).ravel() for a, b in ((u0, p[0]), (ur, p[0]), (u0, p[1]), (urr, p[0]), (u0, p[2]))]
                sl = slice(j*nr*ny, (j + 1)*nr*ny)
                for i in range(6):
                    P[row + i, sl] = sum(K[k, i, j]*bl[k] for k in range(5))
                Q[row + j, sl] = bl[0]
            row += 6
    sc = 1/np.linalg.norm(Q, axis=1)[:, None]
    ev = np.linalg.eigvals(np.linalg.solve(Q*sc, P*sc))
    ev = ev[ev.real > 0.02]
    return ev[np.argsort(-ev.real)], ric


def hessian_residual(s, c):
    """max |L(Hess psi)| / max |R_acbd (Hess psi)^cd| for the harmonic function psi = P_2(X) P_2(y), X = (2r-1-s^2)/(1-s^2)."""
    k = 2/(1 - s*s)
    X = lambda r: (2*r - 1 - s*s)/(1 - s*s)

    def u(r, y):                                               # Hess psi in the basis
        gg, ii, bs = fields(r, y, s)
        G, _ = christoffel(gg, ii)
        A, B = (3*X(r)**2 - 1)/2, (3*y*y - 1)/2
        d = np.array([0, 3*X(r)*k*B, 3*y*A, 0])
        H = np.zeros((4, 4))
        H[1, 1], H[2, 2], H[1, 2] = 3*k*k*B, 3*A, 9*X(r)*k*y
        H[2, 1] = H[1, 2]
        H = H - np.einsum('ecb,e->cb', G, d)
        return np.linalg.solve(np.array([[b[0][i] for b in bs] for i in IDX]), np.array([H[i] for i in IDX]))
    worst = scale = 0.0
    e = 2e-3
    for r in (1.3, 1.9, 3.1):
        for y in (0.15, 0.5, 0.8):
            f = {i: u(r + i*e, y) for i in (-2, -1, 1, 2)}
            g = {i: u(r, y + i*e) for i in (-2, -1, 1, 2)}
            u0 = u(r, y)
            d1 = lambda q: (8*(q[1] - q[-1]) - (q[2] - q[-2]))/(12*e)
            d2 = lambda q: (16*(q[1] + q[-1]) - (q[2] + q[-2]) - 30*u0)/(12*e*e)
            ders = [u0, d1(f), d1(g), d2(f), d2(g)]
            K, _, _ = operator(r, y, s, c)
            K0, _, _ = operator(r, y, s, c - 1)
            worst = max(worst, abs(sum(K[i] @ ders[i] for i in range(5))).max())
            scale = max(scale, abs((K[0] - K0[0]) @ u0).max())
    return worst/scale


# s, value of m M printed in the paper (22 x 5 polynomials), agreement that is asked for
TABLE = [(0.0, 0.438081, 5e-6), (0.1, 0.446156, 5e-6), (0.3, 0.514171, 5e-6), (0.5, 0.670246, 5e-6),
         (0.6, 0.795524, 2e-5), (0.7, 0.966504, 2e-5), (0.8, 1.203008, 5e-5), (0.9, 1.547084, 1e-3)]


def main():
    good = True

    def check(name, ok, control=False):
        nonlocal good
        good &= bool(ok)
        word = ('rejected, as it should be' if ok else 'NOT REJECTED: FAILED') if control else ('ok' if ok else 'FAILED')
        print(f'{name}: {word}', flush=True)

    for s in (0.0, 0.5, 0.9):
        a, b = hessian_residual(s, 2.0), hessian_residual(s, 1.9)
        check(f'Hessian of a harmonic function, s = {s}, residual {a:.1e}', a < 1e-5)
        check(f'  control c = 1.9, residual {b:.1e}', b > 1e-2, control=True)
    ev, _ = spectrum(0.0, 16, 4, 1.9)
    p = np.sqrt(ev[0].real)
    check(f'control c = 1.9 at spin 0: m r+ = {p:.6f} instead of {PSTAR:.6f}', abs(p - PSTAR) > 1e-3, control=True)
    print('     s     a/M        mu       m r+   m M (22 x 5)   m M (18 x 4)   number  |Ricci|')
    for s, mM, tol in TABLE:
        ev, ric = spectrum(s, 22, 5)
        lo, _ = spectrum(s, 18, 4)
        v, w = np.sqrt(ev[0].real)*(1 + s*s)/2, np.sqrt(lo[0].real)*(1 + s*s)/2
        print(f'{s:6.3f} {2*s/(1+s*s):7.4f} {ev[0].real:10.6f} {np.sqrt(ev[0].real):9.6f}   {v:10.6f}     {w:10.6f}      {len(ev)}     {ric:.0e}')
        check('  one real eigenvalue, value of the paper',
              len(ev) == 1 and abs(ev[0].imag) < 1e-9 and abs(v - mM) < tol and abs(w - v) < 40*tol and ric < 1e-6)
        if s == 0:
            check(f'  p_* = {PSTAR:.6f}', abs(np.sqrt(ev[0].real) - PSTAR) < 5e-6)
            check('  0.44 of East and Siemonsen', round(v, 2) == 0.44)
    s = (1 - np.sqrt(1 - 0.998**2))/0.998
    ev, _ = spectrum(s, 27, 7)
    v = np.sqrt(ev[0].real)*(1 + s*s)/2
    check(f'a/M = 0.998, 27 x 7: m M = {v:.5f}, one eigenvalue; 1.73 of East and Siemonsen', len(ev) == 1 and round(v, 2) == 1.73)
    print('RESULT ALL CHECKS PASSED' if good else 'RESULT SOME CHECKS FAILED')
    return 0 if good else 1


if __name__ == '__main__':
    sys.exit(main())

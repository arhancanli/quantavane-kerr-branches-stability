#!/usr/bin/env python3
"""Direction and thermodynamics of the black holes that branch off Kerr in quadratic gravity, close to the threshold.
Floating point, no error bounds. Units: horizon radius r_+ = 1, spin parameter s, a/M = 2 s/(1+s^2), mu = (m r_+)^2.

h is the threshold mode on Kerr, Delta_L h = -mu0 h (computed with kerr_thresholds.py). int is the integral with the weight Sigma sin(theta).
   N = int <h,h>,   c3 = int ( -4 <h,k2> - mu0 tr h^3 ),   k2 = second order of the Ricci tensor of K + x h.
The holes of the branch are K + x h + O(x^2) with mu - mu0 = (c3/N) x + O(x^2). E is defined by: Wald entropy = (area/4)(1 - E) + constant.

Tests: 1. Spin 0: d/(mu-mu0) for d = r_h f'(r_h) - 1 of the second static hole, and the coefficient k in M_b - M_Schw = -k (S - S_0)^3;
both are known with rigorous bounds from the paper on the static holes.  2. c3 from third differences of the action of K + x h, which use
the full Ricci tensor and not the formula for c3, at one spin on each side of the reversal.  3. Trace and divergence of h are small.
4. Two resolutions agree on the point where c3 = 0.  5. The table of the paper is reproduced.
Control: with the sign of the part with k2 reversed test 1 has to fail."""
import sys
import time
import numpy as np
from numpy.polynomial import chebyshev as Ch, legendre as Le
import kerr_thresholds as kt

BASE, MODES = {}, {}


def radial(x, nr):
    """1/r^2 times Chebyshev polynomials in x = 1/r, with two derivatives in r"""
    if nr not in BASE:
        BASE[nr] = [[b, b.deriv(1), b.deriv(2)] for b in (Ch.Chebyshev(e, domain=[0, 1]) for e in np.eye(nr))]
    f0, f1, f2 = (np.array([b[k](x) for b in BASE[nr]]) for k in range(3))
    u0, u1, u2 = x*x*f0, 2*x*f0 + x*x*f1, 2*f0 + 4*x*f1 + x*x*f2
    return u0, -x*x*u1, x**4*u2 + 2*x**3*u1


def angular(y, ny, j):
    """Legendre polynomials in y = cos(theta), even ones, odd ones for the (r, theta) component, with two derivatives"""
    odd, p = (1 if j == 4 else 0), [[], [], []]
    for m in range(ny):
        e = np.zeros(2*m + odd + 1)
        e[-1] = 1
        for k in range(3):
            p[k].append(Le.legval(y, Le.legder(e, k) if k else e))
    return [np.array(q) for q in p]


def mode(s, nr, ny):
    """largest eigenvalue mu0, coefficients c[component, radial, angular] of its mode, number of eigenvalues > 0.02"""
    if (s, nr, ny) in MODES:
        return MODES[s, nr, ny]
    xs = (1 + np.cos(np.pi*(np.arange(nr) + .5)/nr))/2
    ys = Le.leggauss(2*ny)[0]
    ys = ys[ys > 0]
    n = 6*nr*ny
    P, Q, row = np.zeros((n, n)), np.zeros((n, n)), 0
    for x in xs:
        u = radial(x, nr)
        for y in ys:
            K, _, _ = kt.operator(1/x, y, s, 2.0)
            for j in range(6):
                p = angular(y, ny, j)
                bl = [np.outer(u[a], p[b]).ravel() for a, b in ((0, 0), (1, 0), (0, 1), (2, 0), (0, 2))]
                sl = slice(j*nr*ny, (j + 1)*nr*ny)
                for i in range(6):
                    P[row + i, sl] = sum(K[k, i, j]*bl[k] for k in range(5))
                Q[row + j, sl] = bl[0]
            row += 6
    sc = 1/np.linalg.norm(Q, axis=1)[:, None]
    ev, V = np.linalg.eig(np.linalg.solve(Q*sc, P*sc))
    big = [i for i in range(n) if ev[i].real > 0.02]
    i = max(big, key=lambda q: ev[q].real)
    if abs(ev[i].imag) > 1e-9:
        raise SystemExit('FAILED: the threshold is not real')
    v = V[:, i]
    MODES[s, nr, ny] = ev[i].real, (v/v[np.argmax(abs(v))]).real.reshape(6, nr, ny), len(big)
    return MODES[s, nr, ny]


def jets(R, y, s, c, nr, ny):
    """Kerr metric, its inverse and h, each with the derivatives r, y, rr, ry, yy"""
    gg, ii, bs = kt.fields(R, y, s)
    u, h = radial(1/R, nr), np.zeros((6, 4, 4))
    for j, b in enumerate(bs):
        p = angular(y, ny, j)
        f = [u[a] @ c[j] @ p[k] for a, k in ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))]
        h[0] += f[0]*b[0]
        h[1] += f[1]*b[0] + f[0]*b[1]
        h[2] += f[2]*b[0] + f[0]*b[2]
        h[3] += f[3]*b[0] + 2*f[1]*b[1] + f[0]*b[3]
        h[4] += f[4]*b[0] + f[1]*b[2] + f[2]*b[1] + f[0]*b[4]
        h[5] += f[5]*b[0] + 2*f[2]*b[2] + f[0]*b[5]
    return gg, ii, h


def points(nr, ny):
    gx, gw = Le.leggauss(2*nr + 8)
    ya, yw = Le.leggauss(4*ny + 6)
    return [((x + 1)/2, w/2, y, 2*v) for x, w in zip(gx, gw) for y, v in zip(ya, yw) if y > 0]


def run(s, nr, ny, sign=1.0):
    """mu0, N, c3, average of g_perp^ab h_ab over the horizon"""
    mu0, c, nbig = mode(s, nr, ny)
    N = A3 = H3 = trm = dvm = nm = 0.0
    for x, wx, y, wy in points(nr, ny):
        R = 1/x
        gg, ii, h = jets(R, y, s, c, nr, ny)
        G, _ = kt.christoffel(gg, ii)
        I, W = ii[0], wx*wy*R*R*(R*R + s*s*y*y)
        hm = I @ h[0]                                          # h^a_b
        D = np.array([-(G[:, k, :].T @ h[0] + h[0] @ G[:, k, :]) for k in range(4)])
        D[1] += h[1]
        D[2] += h[2]                                           # D[k,a,b] = nabla_k h_ab
        C1 = np.einsum('de,eab->dab', I, (np.einsum('abd->dab', D) + np.einsum('bad->dab', D) - D)/2)
        Du = np.einsum('ck,ai,bj,kij->cab', I, I, I, D)
        A3 += W*(np.einsum('cab,cd,dab->', Du, h[0], C1) - np.einsum('ab,cbd,dac->', I @ h[0] @ I, C1, C1))
        n2 = np.trace(hm @ hm)
        N += W*n2
        H3 += W*np.trace(hm @ hm @ hm)
        trm, nm = max(trm, abs(np.trace(hm))), max(nm, abs(n2)**.5)
        dvm = max(dvm, abs(np.einsum('ck,kcb->b', I, D)[1]))
    av = 0.0
    for y, wy in zip(*Le.leggauss(4*ny + 6)):
        gg, ii, h = jets(1 + 1e-7, y, s, c, nr, ny)
        av -= wy/2*(ii[0][2, 2]*h[0][2, 2] + h[0][3, 3]/gg[0][3, 3])          # minus the trace along the horizon; tr h = 0
    return dict(s=s, mu0=mu0, N=N, c3=-4*sign*A3 - mu0*H3, av=av, tr=trm/nm, dv=dvm/nm, n=nbig)


def cubic_from_action(s, nr, ny, eps):
    """third difference of W(x) = - int sqrt|g| (R - (R_ab R^ab - R^2/2)/mu0), g = K + x h"""
    mu0, c, _ = mode(s, nr, ny)
    a = {k: 0.0 for k in (-2, -1, 1, 2)}
    for x, wx, y, wy in points(nr, ny):
        gg, ii, h = jets(1/x, y, s, c, nr, ny)
        for k in a:
            q = gg + k*eps*h
            I = np.linalg.inv(q[0])
            G, dG = kt.christoffel(q, [I, -I @ q[1] @ I, -I @ q[2] @ I])
            Rm = (np.einsum('cadb->abcd', dG) - np.einsum('dacb->abcd', dG)
                  + np.einsum('ace,edb->abcd', G, G) - np.einsum('ade,ecb->abcd', G, G))
            M = I @ np.einsum('abad->bd', Rm)
            t = np.trace(M)
            a[k] -= wx*wy/x**2*np.sqrt(-np.linalg.det(q[0]))*(t - (np.trace(M @ M) - t*t/2)/mu0)
    return ((a[2] - a[-2]) - 2*(a[1] - a[-1]))/(2*eps**3)


def zero(f, a, b, tol):
    fa, fb = f(a), f(b)
    for _ in range(6):
        c = b - fb*(b - a)/(fb - fa)
        a, fa, b, fb = b, fb, c, f(c)
        if abs(fb) < tol:
            break
    return b


# s, m M, dE/d ln mu, coefficient of ((mu-mu0)/mu0)^3 in (S_b - S_Kerr)/S_Kerr at the same M and J
TABLE = [(0.0, 0.438081, -1.472, 0.1474), (0.1, 0.446156, -1.541, 0.1658), (0.2, 0.470941, -1.798, 0.2439), (0.3, 0.514171, -2.514, 0.5417),
         (0.5, 0.670246, 6.964, 6.163), (0.6, 0.795524, 1.830, 0.5555), (0.7, 0.966504, 0.947, 0.2056), (0.8, 1.203008, 0.592, 0.1203)]

if __name__ == '__main__':
    t0, bad = time.time(), []

    def check(name, ok):
        if not ok:
            bad.append(name)
            print('   FAILED: ' + name)

    static = lambda r: -0.25*r['mu0']*r['N']/r['c3']*r['av']
    print('a/M      m r_+     m M       N         c3         dE/dln mu  entropy   (22 x 5 polynomials)')
    for s, mM, dE, dS in TABLE:
        r = run(s, 22, 5)
        q, e = 2*static(r), r['mu0']**3*r['N']**3/r['c3']**2/24/(1 - s*s)
        print('%.4f   %.6f  %.6f  %+.5f  %+.6f  %+.4f    %.4f' % (2*s/(1 + s*s), r['mu0']**.5, r['mu0']**.5*(1 + s*s)/2, r['N'], r['c3'], q, e), flush=True)
        check('table at s = %.1f' % s, abs(r['mu0']**.5*(1 + s*s)/2 - mM) < 2e-6 and abs(q/dE - 1) < 1e-3 and abs(e/dS - 1) < 1e-3)
        check('one threshold, N > 0, trace at s = %.1f' % s, r['n'] == 1 and r['N'] > 0 and r['tr'] < 1e-4)
        if s == 0:
            k = r['mu0']**.5/96*r['N']**3/r['c3']**2
            print('   spin 0: d/(mu-mu0) = %.5f (rigorous: -0.73597 to -0.73595), k = %.5f (rigorous: 0.0713 to 0.0714)' % (q/2, k))
            check('static slope', abs(q/2 + 0.73596) < 2e-4)
            check('static coefficient k', 0.07125 < k < 0.07145)
    z = static(run(0.0, 18, 4, -1.0))
    print('control, reversed sign: d/(mu-mu0) = %.5f, has to be rejected' % z)
    check('the control was not rejected', abs(z + 0.73596) > 0.1)
    for s in (0.3, 0.5):
        r, u, v = run(s, 18, 4), cubic_from_action(s, 18, 4, .02), cubic_from_action(s, 18, 4, .01)
        w = (4*v - u)/3
        print('s = %.1f: c3 = %+.5f by the formula, %+.5f from the action (steps 0.02, 0.01: %+.5f, %+.5f)' % (s, r['c3'], w, u, v), flush=True)
        check('c3 from the action at s = %.1f' % s, abs(w - r['c3']) < 3e-3)
    zs = []
    for nr, ny in ((18, 4), (22, 5)):
        z = zero(lambda t: (lambda r: r['c3']/r['N'])(run(t, nr, ny)), .45, .465, 1e-7)
        mu = mode(z, nr, ny)[0]
        zs.append((2*z/(1 + z*z), mu**.5*(1 + z*z)/2))
        print('c3 = 0 (%d x %d): s = %.6f, a/M = %.6f, m M = %.6f' % ((nr, ny, z) + zs[-1]), flush=True)
    check('point of the reversal', all(abs(a - 0.75631) < 2e-5 and abs(b - 0.62753) < 2e-5 for a, b in zs))
    # sign of S_b - S_Kerr at the same T and Omega: that of d ln mu0/ds - 2 (1-s^2)/(s (1+s^2))
    F = lambda t: np.log(mode(round(t + .01, 9), 18, 4)[0]/mode(round(t - .01, 9), 18, 4)[0])/.02 - 2*(1 - t*t)/(t*(1 + t*t))
    z = zero(F, .55, .6, 1e-6)
    print('entropy at the same T and Omega: the sign changes at s = %.4f, a/M = %.4f' % (z, 2*z/(1 + z*z)))
    check('sign change at the same T and Omega', abs(2*z/(1 + z*z) - 0.86) < 0.01)
    print('time %.0f s' % (time.time() - t0))
    print('RESULT ' + ('ALL CHECKS PASSED' if not bad else 'SOME CHECKS FAILED'))
    sys.exit(1 if bad else 0)
